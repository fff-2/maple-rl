"""PPO에 가르치기를 섞는다. `L = L_PPO + α · 손해`. 장면과 점수는 `expert.py`가 모아 둔 것(notes.pt)이다.

점수는 구하는 데 오래 걸려서 PPO의 장면마다 줄 수는 없으므로, PPO가 배울 때마다 모아 둔 장면에서 뽑아 함께 배운다.

`GuidedPPO`는 손 규칙(`altar_rule.py`)을 가르친다. 규칙은 빨라서 PPO가 겪은 장면에 바로 답을 준다.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import explained_variance


def loss_of_score(logits, gain) -> torch.Tensor:
    """정책대로 고를 때 길잡이보다 잃는 점수의 평균. `gain`은 행동마다 길잡이보다 나은 점수다.

    답 하나를 맞히게 하면(교차 엔트로피) 아무래도 좋은 실수와 치명적인 실수를 똑같이 다룬다.
    """
    return -(logits.softmax(-1) * gain).sum(-1).mean()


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
                        obs, mask, gains = self.notes.draw(self.teach_batch)
                        logits = policy.get_distribution(obs, action_masks=mask).distribution.logits
                        teach_loss = loss_of_score(logits, gains)
                        loss = loss + alpha * teach_loss
                        now["teach_loss"] = teach_loss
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


class GuidedPPO(MaskablePPO):
    """`guide`를 부르기 전에는 보통의 PPO와 같다. 규칙이 나서는 장면에서 규칙의 행동을 `ENOUGH`까지 끌어올린다."""

    ENOUGH = 0.7  # 이 확률을 넘으면 더 밀지 않는다. 탐험이 남고, 규칙보다 나은 행동을 찾을 수 있다

    rule = None

    def guide(self, rule, coef: float, until: float) -> None:
        """`coef`에서 시작해 학습의 `until`에서 0이 된다. 규칙은 시작할 때의 정책 위에 얹는다."""
        self.rule, self.guide_coef, self.guide_until = rule, coef, until
        self.before = copy.deepcopy(self.policy).requires_grad_(False)
        self.before.set_training_mode(False)
        self.first = self.num_timesteps

    def alpha(self) -> float:
        total = self._total_timesteps - self.first
        return self.guide_coef * max(
            1.0 - (self.num_timesteps - self.first) / (self.guide_until * total), 0.0
        )

    def guide_loss(self, dist, obs, mask) -> tuple[torch.Tensor, torch.Tensor]:
        """(손해, 규칙이 나선 장면의 비율). 묶음 전체로 나누어, 몇 안 되는 장면이 묶음을 지배하지 않게 한다."""
        with torch.no_grad():
            base = self.before.get_distribution(obs, action_masks=mask).distribution.logits.argmax(
                1
            )
            answer, used = self.rule(obs, mask.bool(), base)
        logp = dist.distribution.logits.gather(1, answer[:, None])[:, 0]
        short = (math.log(self.ENOUGH) - logp).clamp(min=0.0)
        return (short * used).mean(), used.float().mean()

    def train(self) -> None:
        alpha = self.alpha() if self.rule else 0.0
        if self.rule:
            self.logger.record("train/guide_coef", alpha)
        if alpha == 0.0:
            return super().train()
        policy = self.policy
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        logs: dict[str, list[torch.Tensor]] = {}
        for _ in range(self.n_epochs):
            for b in self.rollout_buffer.get(self.batch_size):
                dist = policy.get_distribution(b.observations, action_masks=b.action_masks)
                values = policy.predict_values(b.observations).flatten()
                logp, entropy = dist.log_prob(b.actions.long().flatten()), dist.entropy().mean()
                adv = (b.advantages - b.advantages.mean()) / (b.advantages.std() + 1e-8)
                change = logp - b.old_log_prob
                ratio = change.exp()
                gain = torch.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                value_loss = (b.returns - values).square().mean()
                short, used = self.guide_loss(dist, b.observations, b.action_masks)
                loss = self.vf_coef * value_loss - gain - self.ent_coef * entropy + alpha * short
                policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                policy.optimizer.step()
                for key, v in {
                    "value_loss": value_loss,
                    "policy_gradient_loss": -gain,
                    "entropy_loss": -entropy,
                    "approx_kl": (ratio - 1 - change).mean(),
                    "clip_fraction": ((ratio - 1).abs() > clip).float().mean(),
                    "guide_loss": short,
                    "guide_used": used,
                }.items():
                    logs.setdefault(key, []).append(v.detach())
        self._n_updates += self.n_epochs
        for key, v in logs.items():
            self.logger.record(f"train/{key}", torch.stack(v).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "rule", "before"]
