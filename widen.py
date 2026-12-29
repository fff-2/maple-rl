"""관측이 늘어난 뒤에도 예전 모델을 이어 학습할 수 있게 입력층을 넓힌다.

새 관측은 맨 뒤에 붙으므로 그 가중치를 0으로 두면 처음에는 예전과 똑같이 행동한다. 옵티마이저의 상태도 함께 옮긴다.
사용법: python widen.py runs/h_gamma/best.zip runs/h_gamma_wide
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch
from sb3_contrib import MaskablePPO

from expert import shape_of, take_over
from gym_wrapper import SimVecEnv


def widen(source: Path, folder: Path) -> MaskablePPO:
    old = MaskablePPO.load(source, device="cpu")
    env = SimVecEnv(1, seed=1)
    new = MaskablePPO("MlpPolicy", env, policy_kwargs=shape_of(str(source)), device="cpu")
    take_over(new.policy, old.policy)
    state = old.policy.optimizer.state_dict()
    for i, p in enumerate(new.policy.parameters()):
        for name, value in state["state"].get(i, {}).items():
            if torch.is_tensor(value) and value.dim() and value.shape != p.shape:
                wide = torch.zeros_like(p)
                wide[:, : value.shape[1]] = value
                state["state"][i][name] = wide
    new.policy.optimizer.load_state_dict(state)
    new.num_timesteps = old.num_timesteps
    folder.mkdir(parents=True)
    new.save(folder / "best.zip")
    scale = source.with_name("scale.json")
    if scale.exists():
        shutil.copy(scale, folder)
    return new


if __name__ == "__main__":
    widen(Path(sys.argv[1]), Path(sys.argv[2]))
