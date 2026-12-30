"""altar_attempts.py <모델> <무작위 실 비율>  해골 2개 전투에서 초록 1·빨강 1이 된 뒤 정화까지의 시도가 어떻게 끝나는지 센다."""

import itertools
import sys
from collections import Counter

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

torch.set_num_threads(1)
name, share, n = sys.argv[1], float(sys.argv[2]), 384
AT = {k: i for k, i, _ in maple_sim.obs_layout()}
pol = MaskablePPO.load(f"runs/{name}/best.zip", device="cuda").policy
k = pol.observation_space.shape[0]
sim = maple_sim.VecSim(
    n, seed=3_460_000_000, damage_mult=1.5, random_threads=share, skulls=(1.0, 2), threads=2
)
obs, mask = sim.reset_batch(3_460_000_000)
alive = np.ones(n, bool)
start = np.full(n, -1)
hp0 = np.zeros(n)
far = np.zeros(n)
up = np.full(n, -1)
ends, T, HP, D, W = Counter(), [], [], [], []
t = 0
win = 0
G = lambda o: np.rint(o[:, AT["green_skulls"]] * 5)
R = lambda o: np.rint(o[:, AT["red_skulls"]] * 5)
while alive.any():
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
    old = obs
    obs, _, done, mask, ended = sim.step_batch(a.astype(np.int64))
    t += 1
    new = obs.copy()
    out = {}
    for e in ended:
        new[e["env"]] = e["obs"]
        out[e["env"]] = e
    r0, r1 = R(old), R(new)
    for i in np.flatnonzero(alive):
        if start[i] < 0 and r1[i] > 0 and i not in out:
            start[i], hp0[i], up[i] = t, old[i, AT["hp_ratio"]], -1
        elif start[i] >= 0:
            if up[i] < 0 and new[i, AT["altar_active"]] > 0:
                up[i] = t
                far[i] = abs(new[i, AT["altar_rel_x"]]) * 1792
            if i in out:
                how = (
                    "클리어"
                    if out[i]["outcome"] == "clear"
                    else "시간 초과"
                    if out[i]["outcome"] == "timeout"
                    else "HP로 짐"
                    if new[i, AT["respawn"]] > 0
                    else "실로 짐"
                )
            elif r1[i] == 0:
                how = "정화" if G(new)[i] == 2 else "낫"
            else:
                continue
            ends[how] += 1
            HP.append((hp0[i], how))
            W.append((t - start[i], how))
            D.append((far[i], how))
            start[i] = -1
    alive &= ~done
tot = sum(ends.values())
print(
    name,
    f"무작위 {share:.0%} 시도 {tot}번 ({tot / n:.2f}번/판):",
    ", ".join(f"{k} {v / tot:.0%}" for k, v in ends.most_common()),
)
ok = [w for w, h in W if h == "정화"]
print(f"  정화까지 초: 중앙 {np.median(ok) / 15:.1f}, 90% {np.percentile(ok, 90) / 15:.1f}")
for lab, X, cuts in (
    ("맞을 때 HP", HP, (0, 0.2, 0.4, 0.6, 1.01)),
    ("제단까지 px", D, (0, 300, 700, 1100, 1800)),
):
    print(
        "  " + lab,
        " | ".join(
            f"{lo:g}~{hi:g}: {np.mean([h == '정화' for x, h in X if lo <= x < hi]):.0%} ({sum(lo <= x < hi for x, _ in X)})"
            for lo, hi in itertools.pairwise(cuts)
        ),
    )
