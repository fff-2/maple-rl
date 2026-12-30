import sys

sys.path[:0] = [sys.argv[1], "."]
import maple_sim
import numpy as np
import torch

torch.set_num_threads(2)
from sb3_contrib import MaskablePPO

from evaluate import model_policy

at = {n: i for n, i, _ in maple_sim.obs_layout()}
N = 512
pol = model_policy(MaskablePPO.load("runs/mix3_big/best.zip", device="cpu"))
s = maple_sim.VecSim(N, seed=5_500_000_000, damage_mult=3.0, threads=2)
o, m = s.reset_batch(5_500_000_000)
done = set()
prev = np.ones(N)
rows = []
G = np.arange(0.9, 0.05, -0.1)
while len(done) < N:
    b = o[:, at["boss_hp_ratio"]]
    for g in G:
        for i in np.flatnonzero((prev > g) & (b <= g)):
            if i not in done:
                rows.append(
                    (
                        round(g, 1),
                        round(o[i, at["green_skulls"]] * 5),
                        round(o[i, at["red_skulls"]] * 5),
                        o[i, at["hp_ratio"]],
                        o[i, at["time_left"]],
                        o[i, at["scythe_timer"]],
                    )
                )
    prev = b.copy()
    o, _, _, m, e = s.step_batch(np.asarray(pol(s, o, m), np.int64))
    for x in e:
        done.add(x["env"])
R = np.array(rows)
print("보스HP 판수 | 남은 해골 평균 [1,2,3,4,5개 비율] | 빨강 평균 | HP 평균 10/50/90% | 남은 시간")
for g in G:
    r = R[np.isclose(R[:, 0], g)]
    k = r[:, 1] + r[:, 2]
    print(
        f"{g:.1f} {len(r):4d} | {k.mean():.2f}",
        np.round([np.mean(k == j) for j in range(1, 6)], 2),
        f"| {r[:, 2].mean():.2f} | {r[:, 3].mean():.2f}",
        np.round(np.percentile(r[:, 3], [10, 50, 90]), 2),
        f"| {r[:, 4].mean():.2f}",
    )
