"""초록, 빨간 해골의 조합마다 거기서 시작했을 때의 승률. 제단을 막은 값도 함께 잰다. mixes.py 모델.zip

같은 조합도 시작 해골 수에 따라 필요한 촛불이 다르다. 그래서 제단을 부를 수 있는지로도 나눠 잰다.
"""

import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

HARD = {"random_threads": 1.0, "random_start": 1.0, "mist_damage": 0.3, "downed_damage": 0.2}
N, SEED = 2048, 3_780_000_000

torch.set_num_threads(1)
policy = MaskablePPO.load(sys.argv[1], device="cuda").policy
at = {n: i for n, i, _ in maple_sim.obs_layout()}
sims = [
    maple_sim.VecSim(N, seed=SEED, threads=5, damage_mult=1.5, hit_damage=1.5, brink=1.0, **HARD)
    for _ in range(2)
]
now, ends = [list(s.reset_batch(SEED)) for s in sims], [{}, {}]
now0 = now[0][0].copy()
green, red = (np.rint(now[0][0][:, at[k]] * 5).astype(int) for k in ("green_skulls", "red_skulls"))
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
won = np.array([[g[i]["outcome"] == "clear" for i in range(N)] for g in ends])
used = np.array([ends[0][i]["purifies"] > 0 for i in range(N)])
print(
    f"모두: 승률 {won[0].mean():.1%}, 제단 막음 {won[1].mean():.1%}, 제단 쓴 판 {used.mean():.0%}"
)
for g, r in sorted(set(zip(green.tolist(), red.tolist(), strict=True))):
    here = (green == g) & (red == r)
    print(
        f"초록 {g} 빨강 {r}: {won[0][here].mean():.0%}, 제단 막음 {won[1][here].mean():.0%}, "
        f"제단 쓴 판 {used[here].mean():.0%} ({here.sum()}판)"
    )

# 필요한 촛불 가운데 켜진 비율로, 실에 몇 번 더 맞아야 제단이 생기는지 구한다
ratio, health = (now0[:, at[k]] for k in ("candle_ratio", "hp_ratio"))
more = np.rint(red / ratio).astype(int) - red
kinds = {
    "제단이 바로 생김": more <= 0,
    "한 번 더 맞으면 제단": (more == 1) & (green > 1),
    "두 번 더 맞으면 제단": (more == 2) & (green > 2),
    "더 맞으면 제단보다 먼저 짐": (more > 0) & (green <= more),
}
for name, kind in kinds.items():
    for band, inside in (("HP 40% 미만", health < 0.4), ("HP 40% 이상", health >= 0.4)):
        here = kind & inside
        print(
            f"{name}, {band}: {won[0][here].mean():.0%}, 제단 막음 {won[1][here].mean():.0%}, "
            f"제단 쓴 판 {used[here].mean():.0%} ({here.sum()}판)"
        )
