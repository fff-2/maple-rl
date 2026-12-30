"""where.py <모델> <무작위 실 비율>  해골 5개, 1.5배 전투 128판에서 맵의 어디에 있었는지 센다."""

import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from grow import heads

torch.set_num_threads(1)
name, share = sys.argv[1], float(sys.argv[2])
AT = {n: i for n, i, _ in maple_sim.obs_layout()}
pol = MaskablePPO.load(f"runs/{name}/best.zip", device="cuda").policy
k = pol.observation_space.shape[0]
n = 128
sim = maple_sim.VecSim(n, seed=3_450_000_000, damage_mult=1.5, random_threads=share, threads=2)
obs, mask = sim.reset_batch(3_450_000_000)
alive, xs = np.ones(n, bool), []
while alive.any():
    xs.append(((obs[alive, AT["player_x"]] + 1) * 896).copy())
    with torch.no_grad():
        a = (
            heads(
                pol,
                torch.as_tensor(obs[:, :k], device="cuda"),
                torch.as_tensor(mask, device="cuda"),
            )[0]
            .argmax(1)
            .cpu()
            .numpy()
        )
    obs, _, done, mask, _ = sim.step_batch(a.astype(np.int64))
    alive &= ~done
x = np.concatenate(xs)
h = np.histogram(x, [0, 400, 900, 1400, 1793])[0] / len(x)
print(
    f"{name} 무작위 {share:.0%}: 왼쪽 0~400 {h[0]:.0%} | 400~900 {h[1]:.0%} | 900~1400 {h[2]:.0%} | 오른쪽 1400~ {h[3]:.0%}"
)
