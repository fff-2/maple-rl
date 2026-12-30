"""hit_cost.py <모델>  실에 한 번 맞을 때 잃는 HP를 맞은 순간의 상황별로 잰다. 해골 5개, 1.5배."""

import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from methods.altar_rule import AltarRule
from tools.grow import heads

torch.set_num_threads(1)
L = maple_sim.obs_layout()
AT = {n: i for n, i, _ in L}
SIZE = {n: s for n, _, s in L}
if len(sys.argv) < 2:
    print([(n, s) for n, _, s in L][:60])
    raise SystemExit
n, W = 256, 105  # 7초: 묶임 1.6초, 조각 3.9초 뒤
pol = MaskablePPO.load(f"runs/{sys.argv[1]}/best.zip", device="cuda").policy
k = pol.observation_space.shape[0]
rule = AltarRule(go_hp=2, free_hit=False, hit_below=0.4, boss_above=0.4, bank=0.7, flush=45)
sim = maple_sim.VecSim(n, seed=3_480_000_000, damage_mult=1.5, threads=2)
obs, mask = sim.reset_batch(3_480_000_000)
alive = np.ones(n, bool)
H, G, R, P, F, Lk, Aw, Bx, Al = ([] for _ in range(9))
t = 0
while alive.any() and t < 6000:
    g = lambda name, now=obs: now[:, AT[name]].copy()
    hp = np.where(alive, g("hp_ratio"), np.nan)
    H.append(hp)
    G.append(np.rint(g("green_skulls") * 5))
    R.append(np.rint(g("red_skulls") * 5))
    P.append(obs[:, AT["boss_phase"] : AT["boss_phase"] + 4].argmax(1))
    Lk.append(g("hp_lock") > 0)
    Aw.append(g("boss_away") > 0)
    Bx.append(np.abs(g("boss_rel_x")) * 1792)
    Al.append(g("respawn") > 0)
    F.append(g("hurt_iframe"))
    with torch.no_grad():
        o, m = torch.as_tensor(obs, device="cuda"), torch.as_tensor(mask, device="cuda")
        a = rule(o, m, heads(pol, o[:, :k], m)[0].argmax(1))[0].cpu().numpy()
    obs, _, done, mask, _ = sim.step_batch(a.astype(np.int64))
    alive &= ~done
    t += 1
H, G, R, P, Lk, Aw, Bx, Al = map(np.array, (H, G, R, P, Lk, Aw, Bx, Al))
drop = np.maximum(H[:-1] - H[1:], 0)
drop = np.vstack([np.zeros((1, n)), np.nan_to_num(drop)])  # 회복은 세지 않는다
C = np.cumsum(drop, 0)
dead = np.cumsum(np.vstack([np.zeros((1, n)), (Al[1:] & ~Al[:-1])]), 0)
T = len(H)
ok = lambda t, i: t + W < T and not np.isnan(H[t + W, i])
hit = np.argwhere((R[1:] > R[:-1]) & ~np.isnan(H[1:])) + [1, 0]
hit = np.array([(a, b) for a, b in hit if ok(a, b)])
rng = np.random.default_rng(0)
base = np.array(
    [
        (a, b)
        for a, b in zip(rng.integers(100, T - W - 1, 40000), rng.integers(0, n, 40000))
        if ok(a, b) and (R[a : a + W, b] == R[a, b]).all()
    ]
)


def cost(q):
    a, b = q[:, 0], q[:, 1]
    return C[a + W, b] - C[a, b], dead[a + W, b] - dead[a, b]


def show(name, q):
    if len(q) < 15:
        print(f"  {name}: {len(q)}번뿐")
        return
    c, d = cost(q)
    print(
        f"  {name}: {len(q)}번, 7초 동안 잃는 HP {c.mean():.0%} (±{1.96 * c.std() / len(c) ** 0.5:.0%}), 그 사이 죽음 {d.mean():.0%}"
    )


print(sys.argv[1])
show("맞지 않은 때", base)
show("맞았을 때 전부", hit)
a, b = hit.T
for name, m in (
    ("HP 고정 중", Lk[a, b]),
    ("보스가 사라진 동안", Aw[a, b]),
    *[
        (f"보스 {x}", (P[a, b] == i) & ~Lk[a, b] & ~Aw[a, b])
        for i, x in enumerate(("대기", "예고", "판정", "후딜"))
    ],
    ("보스와 150px 안", Bx[a, b] < 150),
    ("150~400px", (Bx[a, b] >= 150) & (Bx[a, b] < 400)),
    ("400px 밖", Bx[a, b] >= 400),
):
    show(name, hit[m])
hp = H[a - 1, b]
for lo, hi in ((0, 0.4), (0.4, 0.7), (0.7, 1.01)):
    show(f"맞기 전 HP {lo:g}~{hi:g}", hit[(hp >= lo) & (hp < hi)])
