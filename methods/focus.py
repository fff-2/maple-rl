"""TD-error로 집중할 곳을 스스로 찾는 연습. 사람은 목표 조건과 집중할 비율만 정한다.

예상이 많이 빗나간 곳일수록 배울 것이 많다고 본다. 두 가지를 고른다.
- 시작 칸: 해골 수와 보스 HP로 나눈 칸마다 TD-error의 크기를 재서, 큰 칸에서 전투를 더 자주 시작한다.
- 장면: 묶음마다 예상보다 가장 크게 나빠진 전투의 처음 장면을 모아 다시 한다.

TD-error는 실수가 아니라 운 때문에도 커진다. 그래서 목표 조건에서 시작하는 전투를 남기고, 장면의 그 뒤 전개는 매번 새로 뽑는다.
"""

from __future__ import annotations

import maple_sim
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

AT = {name: start for name, start, _ in maple_sim.obs_layout()}
SKULLS, BINS = 4, 10  # 해골 2~5개 × 보스 HP 10칸
FULL = BINS - 1  # 보스 HP가 가득한 칸


def td_errors(advantages, starts, decay: float) -> np.ndarray:
    """GAE를 풀어 스텝마다의 TD-error를 되찾는다. `starts`는 그 스텝이 새 전투의 처음인지, `decay`는 γλ."""
    after = np.zeros_like(advantages)
    after[:-1] = advantages[1:] * (1.0 - starts[1:])
    return advantages - decay * after


def cells(obs) -> np.ndarray:
    """장면마다 시작 칸의 번호. 해골이 하나 남은 장면은 2개 칸에 넣는다."""
    skulls = np.rint((obs[..., AT["green_skulls"]] + obs[..., AT["red_skulls"]]) * 5)
    hp = np.ceil(obs[..., AT["boss_hp_ratio"]] * BINS) - 1
    row = np.clip(skulls, 2, 5) - 2
    return (row * BINS + np.clip(hp, 0, FULL)).astype(np.int64)


def turned_worse(errors, starts, skip: int) -> np.ndarray:
    """전투마다, 묶음의 처음에 하던 싸움이 예상보다 얼마나 나빠졌는지(양수). 끝나기 직전 `skip`스텝은 이미 늦었으므로 뺀다."""
    n = len(errors)
    ended = starts[1:] > 0
    stop = np.where(ended.any(0), ended.argmax(0) + 1 - skip, n)
    inside = np.arange(n)[:, None] < stop
    return np.maximum(-(errors * inside).sum(0), 0.0)


class Focus(BaseCallback):
    KEEP = 1 / 32  # 묶음마다 이만큼의 전투에서 장면을 모은다
    SKIP = 30  # 2초
    SLOW = 0.9  # 칸마다의 크기를 천천히 바꾼다
    SLOWER = 0.99  # 견줄 예전 크기
    HOLD, END = 0.8, 0.95  # 장면 다시 하기는 학습의 80%까지 하고 95%에서 0이 된다

    def __init__(
        self, sim, scenes: float, starts: float, goal: dict[int, float], progress: bool = False
    ) -> None:
        """`scenes`는 고른 장면에 쓸 스텝의 비율, `starts`는 TD-error로 고른 칸에서 시작할 전투의 비율(0이면 쓰지 않음).
        나머지 전투는 `goal`(해골 수 → 비율)대로 보스 HP 100%에서 시작한다.
        `progress`면 TD-error의 크기가 아니라 크기가 바뀌는 정도로 고른다. 다 배워도 남는 운의 몫은 바뀌지 않으므로 빠진다."""
        super().__init__()
        self.sim, self.scenes, self.starts, self.progress = sim, scenes, starts, progress
        self.goal = np.zeros(SKULLS * BINS)
        for skulls, share in goal.items():
            self.goal[(skulls - 2) * BINS + FULL] = share
        self.size = np.full(SKULLS * BINS, np.nan)
        self.before = self.size.copy()
        if starts:
            self.sim.set_start_cells(self.weights().tolist())
        if scenes:
            self.sim.set_hard_share(scenes)

    def weights(self) -> np.ndarray:
        """칸마다 시작할 확률. 아직 가 보지 않은 칸은 가장 큰 칸만큼 궁금한 것으로 본다."""
        size = np.abs(self.size - self.before) if self.progress else self.size
        top = 1.0 if np.isnan(size).all() else np.nanmax(size)
        size = np.where(np.isnan(size), top, size) + 1e-9
        return (1.0 - self.starts) * self.goal + self.starts * size / size.sum()

    def share(self, done: float) -> float:
        return self.scenes * float(np.clip((self.END - done) / (self.END - self.HOLD), 0.0, 1.0))

    def _on_training_start(self) -> None:
        self.first = self.num_timesteps

    def _on_rollout_start(self) -> None:
        if self.scenes:
            self.sim.mark_scenes()

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        buffer, model = self.model.rollout_buffer, self.model
        starts = buffer.episode_starts
        errors = td_errors(buffer.advantages, starts, model.gamma * model.gae_lambda)
        if self.scenes:
            self.collect(errors, starts)
        if self.starts:
            self.learn(errors, buffer.observations)

    def collect(self, errors, starts) -> None:
        worse = turned_worse(errors, starts, self.SKIP)
        most = np.argsort(-worse)[: max(int(len(worse) * self.KEEP), 1)]
        most = most[worse[most] > 0]
        self.sim.keep_scenes(most.tolist())
        total = self.locals["total_timesteps"] - self.first
        share = self.share((self.num_timesteps - self.first) / total)
        self.sim.set_hard_share(share)
        self.logger.record("focus/share", share)
        self.logger.record("focus/worse", float(worse[most].mean()) if len(most) else 0.0)

    def learn(self, errors, obs) -> None:
        at = cells(obs).ravel()
        count = np.bincount(at, minlength=len(self.size))
        now = np.bincount(at, np.abs(errors).ravel(), len(self.size)) / np.maximum(count, 1)

        def follow(kept, rate):
            old = np.where(np.isnan(kept), now, kept)
            return np.where(count > 0, rate * old + (1 - rate) * now, kept)

        self.size, self.before = follow(self.size, self.SLOW), follow(self.before, self.SLOWER)
        weights = self.weights()
        self.sim.set_start_cells(weights.tolist())
        # 어디에 집중하는지 볼 수 있게 남긴다
        by = weights.reshape(SKULLS, BINS)
        for k in range(SKULLS):
            self.logger.record(f"focus/skulls_{k + 2}", float(by[k].sum()))
        self.logger.record(
            "focus/boss_hp", float((by.sum(0) * (np.arange(BINS) + 0.5)).sum() / BINS)
        )
