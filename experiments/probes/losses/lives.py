"""lives.py <이름>: 목숨과 제단을 어떻게 쓰는지 센다 (1.5배, 768판, 진단용 시드)"""

import sys
from collections import Counter

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

torch.set_num_threads(2)
n = 768
name = sys.argv[1]
p = MaskablePPO.load(f"runs/{name}/best.zip", device="cuda").policy
k = p.observation_space.shape[0]
sim = maple_sim.VecSim(n, seed=3_100_000_000, damage_mult=1.5)
obs, mask = sim.reset_batch(3_100_000_000)
lay = (
    {
        r["name"] if isinstance(r, dict) else r[0]: (r["start"] if isinstance(r, dict) else r[1])
        for r in maple_sim.obs_layout()
    }
    if hasattr(maple_sim, "obs_layout")
    else {}
)
a_on = lay.get("altar_active")
res = {}
act = np.zeros(15)
altar = 0
steps = 0
can = 0
while len(res) < n:
    run = np.array([i not in res for i in range(n)])
    with torch.no_grad():
        a = (
            heads(
                p, torch.as_tensor(obs[:, :k], device="cuda"), torch.as_tensor(mask, device="cuda")
            )[0]
            .argmax(1)
            .cpu()
            .numpy()
        )
    act += np.bincount(a[run], minlength=15)
    steps += run.sum()
    if a_on is not None:
        altar += (obs[run, a_on] > 0).sum()
    can += mask[run, 9].sum()
    obs, _, _, mask, end = sim.step_batch(a.astype(np.int64))
    for e in end:
        res.setdefault(e["env"], e)
R = list(res.values())
for key in ("deaths", "skulls_lost", "thread_hits", "purifies"):
    c = Counter(int(r[key]) for r in R)
    print(key, {k: f"{100 * v / n:.1f}%" for k, v in sorted(c.items())})
C = [r for r in R if r["outcome"] == "clear"]
print(
    "clear",
    len(C) / n,
    "무사망 클리어",
    sum(r["deaths"] == 0 for r in C) / n,
    "1번 이하",
    sum(r["deaths"] <= 1 for r in C) / n,
)
print("제단이 떠 있던 초/판", altar / n / 15, "누를 수 있던 초/판", can / n / 15)
print("행동", {i: f"{100 * x / steps:.1f}%" for i, x in enumerate(act) if x})
