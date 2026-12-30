"""관측이나 행동이 늘어난 뒤에도 예전 모델을 이어 학습할 수 있게 입력층과 출력층을 넓힌다.

새 관측은 맨 뒤에 붙으므로 그 가중치를 0으로 두면 처음에는 예전과 똑같이 행동한다. 옵티마이저의 상태도 함께 옮긴다.
새 행동은 닮은 행동(`--like`, 기본은 기본공격)의 로짓에 `--shift`를 더한 값에서 시작한다.
사용법: python -m tools.widen runs/h_gamma/best.zip runs/h_gamma_wide
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from methods.expert import grow, shape_of, take_over


def widen(source: Path, folder: Path, like: int = 5, shift: float = -3.0) -> MaskablePPO:
    old = MaskablePPO.load(source, device="cpu")
    env = SimVecEnv(1, seed=1)
    new = MaskablePPO("MlpPolicy", env, policy_kwargs=shape_of(str(source)), device="cpu")
    take_over(new.policy, old.policy)
    known, out = old.action_space.n, new.policy.action_net
    with torch.no_grad():
        out.weight[known:] = out.weight[like]
        out.bias[known:] = out.bias[like] + shift
    state = old.policy.optimizer.state_dict()
    for i, p in enumerate(new.policy.parameters()):
        for name, value in state["state"].get(i, {}).items():
            if torch.is_tensor(value) and value.dim():
                state["state"][i][name] = grow(value, p.shape)
    new.policy.optimizer.load_state_dict(state)
    new.num_timesteps = old.num_timesteps
    folder.mkdir(parents=True)
    new.save(folder / "best.zip")
    scale = source.with_name("scale.json")
    if scale.exists():
        shutil.copy(scale, folder)
    return new


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--like", type=int, default=5)
    ap.add_argument("--shift", type=float, default=-3.0)
    widen(**vars(ap.parse_args()))
