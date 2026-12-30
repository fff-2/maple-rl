"""빨간 해골이 쌓이고 HP가 낮은 채 시작하면 제단을 써서 이기는가. brink.py 모델.zip"""

import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

HARD = {"random_threads": 1.0, "random_start": 1.0, "mist_damage": 0.3, "downed_damage": 0.2}
N, SEED = 768, 3_740_000_000

torch.set_num_threads(1)
policy = MaskablePPO.load(sys.argv[1], device="cuda").policy
sims = [
    maple_sim.VecSim(N, seed=SEED, threads=4, damage_mult=1.5, hit_damage=1.5, brink=1.0, **HARD)
    for _ in range(2)
]
now, ends = [list(s.reset_batch(SEED)) for s in sims], [{}, {}]
while min(map(len, ends)) < N:
    masks = [np.array(m) for _, m in now]
    masks[1][:, 9] = False  # 둘째는 제단을 막는다
    with torch.no_grad():
        obs = torch.as_tensor(np.concatenate([o for o, _ in now]), device="cuda")
        act = heads(policy, obs, torch.as_tensor(np.concatenate(masks), device="cuda"))[0].argmax(1)
    for i, a in enumerate(act.cpu().numpy().astype(np.int64).reshape(2, N)):
        obs, _, _, mask, done = sims[i].step_batch(a)
        now[i] = [obs, mask]
        for e in done:
            ends[i].setdefault(e["env"], e)
for name, got in zip(("제단 사용", "제단 막음"), ends, strict=True):
    won = np.mean([e["outcome"] == "clear" for e in got.values()])
    used = np.mean([e["purifies"] > 0 for e in got.values()])
    error = 1.96 * (won * (1 - won) / N) ** 0.5
    print(f"{name}: 승률 {won:.1%}±{error:.1%}, 제단을 한 번이라도 쓴 판 {used:.0%}")
