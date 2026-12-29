"""PPO에 증류를 섞는다. `L = L_PPO + α · CE(답, 정책)`. 답은 `expert.py`가 모아 둔 장면(notes.pt)이다.

답이 행동 하나라 `KL(선생님 ‖ 정책)`은 교차 엔트로피와 같다. 답은 구하는 데 오래 걸려서 PPO의 장면마다 줄 수는
없으므로, PPO가 배울 때마다 모아 둔 장면에서 뽑아 함께 배운다.
"""

from __future__ import annotations

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import explained_variance


def miss(logits, answer, weight) -> torch.Tensor:
    """중요도를 곱해 평균 낸 교차 엔트로피."""
    each = torch.nn.functional.cross_entropy(logits, answer, reduction="none")
    return (each * weight).sum() / weight.sum()


class TaughtPPO(MaskablePPO):
    """`teach`를 부르기 전에는 보통의 PPO와 같다."""

    notes = None

    def teach(self, notes, coef: float, end: float, until: float, warmup: int, batch: int) -> None:
        """`coef`는 α의 시작 값. 학습의 `until`까지 일정하게 `end`로 바꾼다. 처음 `warmup`번은 가치망만 배운다."""
        self.notes, self.coef, self.coef_end, self.until = notes, coef, end, until
        self.warmup, self.teach_batch = warmup, batch
        self.first, self.rollouts = self.num_timesteps, 0

    def alpha(self) -> float:
        total = self._total_timesteps - self.first
        done = min((self.num_timesteps - self.first) / (self.until * total), 1.0)
        return self.coef + (self.coef_end - self.coef) * done

    def train(self) -> None:
        if self.notes is None:
            return super().train()
        policy = self.policy
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        warm = self.rollouts < self.warmup
        self.rollouts += 1
        alpha = self.alpha()
        logs: dict[str, list[torch.Tensor]] = {}
        for _ in range(self.n_epochs):
            for b in self.rollout_buffer.get(self.batch_size):
                values, logp, entropy = policy.evaluate_actions(
                    b.observations, b.actions.long().flatten(), action_masks=b.action_masks
                )
                value_loss = (b.returns - values.flatten()).square().mean()
                loss = self.vf_coef * value_loss
                now = {"value_loss": value_loss}
                if not warm:
                    adv = (b.advantages - b.advantages.mean()) / (b.advantages.std() + 1e-8)
                    change = logp - b.old_log_prob
                    ratio = change.exp()
                    gain = torch.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                    loss = loss - gain - self.ent_coef * entropy.mean()
                    now |= {
                        "policy_gradient_loss": -gain,
                        "entropy_loss": -entropy.mean(),
                        "approx_kl": (ratio - 1 - change).mean(),
                        "clip_fraction": ((ratio - 1).abs() > clip).float().mean(),
                    }
                    if alpha > 0:
                        obs, mask, answer, weight = self.notes.draw(self.teach_batch)
                        logits = policy.get_distribution(obs, action_masks=mask).distribution.logits
                        teach_loss = miss(logits, answer, weight)
                        loss = loss + alpha * teach_loss
                        now["teach_loss"] = teach_loss
                        now["teach_same"] = (logits.argmax(1) == answer).float().mean()
                policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                policy.optimizer.step()
                for key, v in now.items():
                    logs.setdefault(key, []).append(v.detach())
        self._n_updates += self.n_epochs
        for key, v in logs.items():
            self.logger.record(f"train/{key}", torch.stack(v).mean().item())
        buffer = self.rollout_buffer
        left = explained_variance(buffer.values.flatten(), buffer.returns.flatten())
        self.logger.record("train/explained_variance", float(np.asarray(left)))
        self.logger.record("train/teach_coef", alpha)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "notes"]
