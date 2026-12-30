"""좌우를 뒤집은 장면으로도 배운다.

실과 시작 자리가 무작위면 이 전투는 좌우가 대칭이다. 그래서 겪은 장면을 뒤집은 것도 똑같이 옳은 자료이고,
한쪽에 치우친 습관은 뒤집은 자료와 맞지 않아 남기 어렵다. (Mittal et al. 2024, arXiv 2403.04359의 자료 늘리기)
"""

from __future__ import annotations

import maple_sim
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import explained_variance

LEFT, RIGHT = 1, 2

# 이름: (한 칸짜리 묶음의 길이, 부호를 바꿀 자리). 나머지 이름은 그대로 둔다
SIGNS = {
    "player_x": (1, (0,)),
    "player_vx": (1, (0,)),
    "player_facing": (1, (0,)),
    "boss_rel_x": (1, (0,)),
    "boss_facing": (1, (0,)),
    "altar_rel_x": (1, (0,)),
    "threads": (4, (1, 2)),  # 존재, 위치, 기울기, 시간
    "minions": (4, (1,)),
    "minions_more": (13, (1, 6)),  # 존재, 위치, 종류 4, 방향, ...
    "projectiles": (5, (1, 3)),  # 존재, 위치 x y, 속도 x y
    "mists": (4, (1,)),
}
ROWS = ("thread_danger", "mist_danger", "attack_danger", "thread_near")  # 왼쪽부터 늘어선 자리들
LOOKS = (
    "after_thread",
    "after_attack",
    "after_mist",
    "after_slack",
)  # 행동마다 한 칸. 1은 왼쪽, 2는 오른쪽


def flip_table(size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """`뒤집은 관측 = 관측[:, 자리] * 부호`"""
    order, sign = torch.arange(size), torch.ones(size)
    for full, at, count in maple_sim.obs_layout():
        if at >= size:
            continue
        name = full.removesuffix("_far")
        if name in SIGNS:
            width, places = SIGNS[name]
            for start in range(at, at + count, width):
                for k in places:
                    sign[start + k] = -1.0
        elif name == "zones":  # 존재, 왼쪽 끝, 오른쪽 끝, 왼쪽 높이, 오른쪽 높이, 시간
            for start in range(at, at + count, 6):
                order[start + 1 : start + 5] = torch.tensor([2, 1, 4, 3]) + start
                sign[start + 1 : start + 3] = -1.0
        elif name in ROWS:
            order[at : at + count] = torch.arange(at + count - 1, at - 1, -1)
        elif name in LOOKS:
            order[at + LEFT], order[at + RIGHT] = at + RIGHT, at + LEFT
    return order, sign


class Mirror:
    def __init__(self, size: int, device="cpu"):
        self.order, self.sign = (t.to(device) for t in flip_table(size))
        moves = torch.arange(len(maple_sim.ACTIONS))
        moves[[LEFT, RIGHT]] = moves[[RIGHT, LEFT]]
        self.moves = moves.to(device)

    def obs(self, obs: torch.Tensor) -> torch.Tensor:
        return obs[:, self.order] * self.sign

    def by_action(self, v: torch.Tensor) -> torch.Tensor:
        """행동마다 한 칸인 값(마스크, 로짓)."""
        return v[:, self.moves]

    def action(self, action: torch.Tensor) -> torch.Tensor:
        return self.moves[action]


class MirrorPPO(MaskablePPO):
    """`use_mirror`를 부르기 전에는 보통의 PPO와 같다."""

    mirror = None

    def use_mirror(self) -> None:
        self.mirror = Mirror(self.observation_space.shape[0], self.device)

    def train(self) -> None:
        if self.mirror is None:
            return super().train()
        policy, m = self.policy, self.mirror
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        logs: dict[str, list[torch.Tensor]] = {}
        for _ in range(self.n_epochs):
            for b in self.rollout_buffer.get(self.batch_size):
                actions, masks = (
                    b.actions.long().flatten(),
                    b.action_masks.reshape(len(b.actions), -1),
                )
                n = len(actions)
                values, logp, entropy = policy.evaluate_actions(
                    torch.cat([b.observations, m.obs(b.observations)]),
                    torch.cat([actions, m.action(actions)]),
                    action_masks=torch.cat([masks, m.by_action(masks)]),
                )
                adv = (b.advantages - b.advantages.mean()) / (b.advantages.std() + 1e-8)
                # 뒤집은 장면도 실제로 그 행동을 고른 확률로 나눈다. 뒤집은 장면에서의 옛 확률은 쓰인 적이 없다
                change = logp - b.old_log_prob.repeat(2)
                ratio, adv = change.exp(), adv.repeat(2)
                gain = torch.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip)).mean()
                value_loss = (b.returns.repeat(2) - values.flatten()).square().mean()
                loss = self.vf_coef * value_loss - gain - self.ent_coef * entropy.mean()
                policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), self.max_grad_norm)
                policy.optimizer.step()
                kl, out = ratio - 1 - change, ((ratio - 1).abs() > clip).float()
                for key, v in {
                    "value_loss": value_loss,
                    "policy_gradient_loss": -gain,
                    "entropy_loss": -entropy.mean(),
                    "approx_kl": kl[:n].mean(),
                    "clip_fraction": out[:n].mean(),
                    "mirror_kl": kl[n:].mean(),
                    "mirror_clip_fraction": out[n:].mean(),
                    "mirror_value_gap": (values[:n] - values[n:]).abs().mean(),
                }.items():
                    logs.setdefault(key, []).append(v.detach())
        self._n_updates += self.n_epochs
        for key, v in logs.items():
            self.logger.record(f"train/{key}", torch.stack(v).mean().item())
        buffer = self.rollout_buffer
        left = explained_variance(buffer.values.flatten(), buffer.returns.flatten())
        self.logger.record("train/explained_variance", float(left))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "mirror"]
