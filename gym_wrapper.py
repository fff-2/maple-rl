"""시뮬레이터(`maple_sim`)를 Gymnasium과 Stable-Baselines3에 맞추는 래퍼. 게임 규칙은 여기 두지 않는다."""

from __future__ import annotations

import time
from typing import Any, ClassVar

import gymnasium as gym
import maple_sim
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

OBS_SPACE = spaces.Box(-1.0, 1.0, (maple_sim.OBS_DIM,), np.float32)
ACT_SPACE = spaces.Discrete(maple_sim.NUM_ACTIONS)
ALTAR = 9


def without_altar(mask: np.ndarray) -> np.ndarray:
    """제단을 누를 수 없게 한 마스크. 제단 없이도 이길 수 있는 전투인지 시험할 때 쓴다."""
    mask = mask.copy()
    mask[:, ALTAR] = False
    return mask


class SimVecEnv(VecEnv):
    """전투 여러 개를 Rust에서 한 번에 진행한다. 끝난 전투는 새 시드로 바로 다시 시작한다."""

    def __init__(
        self, num_envs: int, seed: int = 0, block_altar: bool = False, **sim_kwargs: Any
    ) -> None:
        self.block_altar = block_altar
        self.sim = maple_sim.VecSim(num_envs, seed=seed, **sim_kwargs)
        self.masks = np.ones((num_envs, maple_sim.NUM_ACTIONS), dtype=bool)
        self.returns = np.zeros(num_envs)
        self.lengths = np.zeros(num_envs, dtype=np.int64)
        self.started = time.time()
        self.pending_seed: int | None = seed
        self.actions = np.zeros(num_envs, dtype=np.int64)
        super().__init__(num_envs, OBS_SPACE, ACT_SPACE)

    def seed(self, seed: int | None = None) -> list[int | None]:
        self.pending_seed = seed
        return [None if seed is None else seed + i for i in range(self.num_envs)]

    def reset(self) -> np.ndarray:
        obs, self.masks = self.sim.reset_batch(self.pending_seed)
        if self.block_altar:
            self.masks = without_altar(self.masks)
        self.pending_seed = None
        self.returns[:] = 0.0
        self.lengths[:] = 0
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        self.actions = np.asarray(actions, dtype=np.int64)

    def step_wait(self):
        obs, rewards, dones, self.masks, ended = self.sim.step_batch(self.actions)
        if self.block_altar:
            self.masks = without_altar(self.masks)
        self.returns += rewards
        self.lengths += 1
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for e in ended:
            i = e["env"]
            infos[i] = {
                "terminal_observation": e["obs"],
                # 다시 하기를 중간에 끊은 것은 전투가 끝난 것이 아니므로 그 뒤의 가치를 이어 붙인다
                "TimeLimit.truncated": e["truncated"],
                # SB3가 평균 보상과 길이를 기록할 때 읽는 형식
                "episode": {
                    "r": float(self.returns[i]),
                    "l": int(self.lengths[i]),
                    "t": time.time() - self.started,
                },
                "result": {k: v for k, v in e.items() if k not in ("env", "obs")},
            }
            self.returns[i] = 0.0
            self.lengths[i] = 0
        return obs, rewards, dones, infos

    def close(self) -> None:
        pass

    def _count(self, indices) -> int:
        return len(list(self._get_indices(indices)))

    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        if attr_name == "render_mode":
            return [None] * self._count(indices)
        if attr_name == "action_masks":
            return [self.masks[i] for i in self._get_indices(indices)]
        raise AttributeError(attr_name)

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        raise AttributeError(f"{attr_name}은 바꿀 수 없음")

    def env_method(self, method_name: str, *args, indices=None, **kwargs) -> list[Any]:
        # MaskablePPO가 매 스텝 부른다
        if method_name == "action_masks":
            return [self.masks[i] for i in self._get_indices(indices)]
        raise AttributeError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False] * self._count(indices)


class SimGymEnv(gym.Env):
    """전투 하나짜리 표준 Gymnasium 환경. 디버깅과 다른 라이브러리용이며 학습에는 `SimVecEnv`가 빠르다."""

    metadata: ClassVar[dict] = {"render_modes": []}
    observation_space = OBS_SPACE
    action_space = ACT_SPACE

    def __init__(self, **sim_kwargs: Any) -> None:
        self.sim = maple_sim.VecSim(1, threads=1, **sim_kwargs)
        self.mask = np.ones(maple_sim.NUM_ACTIONS, dtype=bool)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        obs, mask = self.sim.reset_batch(int(self.np_random.integers(2**31)))
        self.mask = mask[0]
        return obs[0], {}

    def step(self, action):
        obs, reward, done, mask, ended = self.sim.step_batch(np.array([action], dtype=np.int64))
        self.mask = mask[0]
        if not done[0]:
            return obs[0], float(reward[0]), False, False, {}
        e = ended[0]
        # 제한시간은 게임 규칙이라 시간 초과도 terminated다
        info = {k: v for k, v in e.items() if k not in ("env", "obs")}
        return e["obs"], float(reward[0]), not e["truncated"], e["truncated"], info

    def action_masks(self) -> np.ndarray:
        return self.mask
