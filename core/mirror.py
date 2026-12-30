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


class Guess:
    """정책망에는 `after_*` 칸을 감추고, 대신 그 값을 스스로 맞히게 한다. 싸울 때는 이 칸이 필요 없다.

    가치망은 학습할 때만 쓰므로 그대로 본다. 가려진 칸의 가중치가 0에서 시작해야 한다(`widen.py`로 넓힌 모델).
    """

    def __init__(self, policy, coef: float):
        spans = [(at, n) for name, at, n in maple_sim.obs_layout() if name in LOOKS]
        self.at, self.coef = spans[0][0], coef
        self.end = self.at + sum(n for _, n in spans)
        self.first = policy.mlp_extractor.policy_net[0]
        if self.first.weight[:, self.at : self.end].any():
            raise ValueError("정책망이 이미 after_* 칸을 쓰고 있다")
        self.head = torch.nn.Linear(policy.action_net.in_features, len(LOOKS) * spans[0][1])
        torch.nn.init.zeros_(self.head.weight)  # 처음에는 정책망을 흔들지 않는다
        torch.nn.init.zeros_(self.head.bias)
        self.head.to(policy.device)
        self.optimizer = torch.optim.Adam(self.head.parameters(), lr=1e-3)

    def loss(self, policy, obs: torch.Tensor) -> torch.Tensor:
        want = obs[:, self.at : self.end]
        got = self.head(policy.mlp_extractor.forward_actor(obs))
        can = torch.ones_like(want)
        can[:, : want.shape[1] // len(LOOKS)] = want[:, : want.shape[1] // len(LOOKS)] >= 0
        return ((got - want).square() * can).sum() / can.sum()

    def hide(self) -> None:
        self.first.weight.grad[:, self.at : self.end] = 0.0


class Tutor:
    """`after_*` 칸까지 보는 선생이 같은 장면에서 고를 행동의 확률을 따라 하게 한다. 세기는 0까지 줄인다.

    장면은 학생이 직접 싸우며 만난 것이라, 학생의 실수 뒤에 어떻게 할지도 배운다.
    """

    def __init__(self, policy, coef: float, until: float, first: int = 0):
        self.policy, self.start, self.until = policy.requires_grad_(False), coef, until
        self.first = first  # 이어서 배우면 스텝 수가 0에서 시작하지 않는다
        self.policy.set_training_mode(False)

    def coef(self, steps: int, total: int) -> float:
        done = (steps - self.first) / (total - self.first)
        return self.start * max(0.0, 1.0 - done / self.until)

    def loss(self, policy, obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            want = self.policy.get_distribution(obs, action_masks=masks).distribution
        got = policy.get_distribution(obs, action_masks=masks).distribution
        gap = want.probs * (want.logits - got.logits)
        return torch.where(masks.bool(), gap, 0.0).sum(-1).mean()


class MirrorPPO(MaskablePPO):
    """`use_mirror`를 부르기 전에는 보통의 PPO와 같다."""

    mirror = None
    guess = None
    tutor = None

    def use_mirror(self) -> None:
        self.mirror = Mirror(self.observation_space.shape[0], self.device)

    def use_guess(self, coef: float) -> None:
        self.guess = Guess(self.policy, coef)

    def use_tutor(self, policy, coef: float, until: float) -> None:
        self.tutor = Tutor(policy, coef, until, self.num_timesteps)

    def train(self) -> None:
        if self.mirror is None:
            return super().train()
        policy, m = self.policy, self.mirror
        policy.set_training_mode(True)
        self._update_learning_rate(policy.optimizer)
        clip = self.clip_range(self._current_progress_remaining)
        logs: dict[str, list[torch.Tensor]] = {}
        follow = 0.0
        if self.tutor:
            follow = self.tutor.coef(self.num_timesteps, self._total_timesteps)
            self.logger.record("train/tutor_coef", follow)
        for _ in range(self.n_epochs):
            for b in self.rollout_buffer.get(self.batch_size):
                actions, masks = (
                    b.actions.long().flatten(),
                    b.action_masks.reshape(len(b.actions), -1),
                )
                n = len(actions)
                both = torch.cat([b.observations, m.obs(b.observations)])
                values, logp, entropy = policy.evaluate_actions(
                    both,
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
                if self.guess:
                    self.guess.optimizer.zero_grad()
                    wrong = self.guess.loss(policy, both)
                    logs.setdefault("guess_loss", []).append(wrong.detach())
                    loss = loss + self.guess.coef * wrong
                if follow:
                    gap = self.tutor.loss(policy, both, torch.cat([masks, m.by_action(masks)]))
                    logs.setdefault("tutor_gap", []).append(gap.detach())
                    loss = loss + follow * gap
                loss.backward()
                if self.guess:
                    self.guess.hide()
                    self.guess.optimizer.step()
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
        return [*super()._excluded_save_params(), "mirror", "guess", "tutor"]
