"""상태 점수(Φ)를 더해도, 가치망이 Φ만큼 옮겨 가면 PPO가 쓰는 이득(advantage)이 그대로인지. 그리고 실제 전투에서 Φ의 크기."""

import sys

sys.path[:0] = [sys.argv[1], "."]
import maple_sim
import numpy as np
import torch

torch.set_num_threads(2)
from sb3_contrib import MaskablePPO

at = {n: i for n, i, _ in maple_sim.obs_layout()}
N, T, G, L = 256, 1500, 0.999, 0.95
m = MaskablePPO.load("runs/mix3_big/best.zip", device="cpu")
pol = m.policy


def roll(hp):
    s = maple_sim.VecSim(N, seed=77, damage_mult=3.0, skull_lost=-16.0, hp_value=hp, threads=2)
    o, k = s.reset_batch(77)
    R = []
    D = []
    V = []
    O = []
    g = torch.Generator().manual_seed(0)
    for t in range(T):
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(o))
            d = pol.get_distribution(x, action_masks=np.ascontiguousarray(k)).distribution
            a = torch.multinomial(d.probs, 1, generator=g)[:, 0].numpy()
            v = pol.predict_values(x)[:, 0].numpy()
        O.append(o)
        V.append(v)
        o, r, dn, k, _ = s.step_batch(a)
        R.append(r)
        D.append(dn)
    return np.array(O), np.array(R, float), np.array(D), np.array(V, float)


def phi(O, hp):
    H = O[..., at["hp_ratio"]]
    r = np.round(O[..., at["red_skulls"]] * 5)
    p = 0.6 * O[..., at["candle_ratio"]] + 0.4 * O[..., at["altar_progress"]]
    return ((H - 1) * hp - 3 * r) * (1 - p)


def gae(R, V, D):
    A = np.zeros_like(R)
    last = 0
    for t in range(T - 2, -1, -1):
        nt = ~D[t]
        de = R[t] + G * V[t + 1] * nt - V[t]
        last = de + G * L * nt * last
        A[t] = last
    return A[:-1]


Oa, Ra, Da, Va = roll(8.0)
Ob, Rb, Db, Vb = roll(16.0)
assert (Oa == Ob).all()
P8, P16 = phi(Oa, 8.0), phi(Oa, 16.0)
A8 = gae(Ra, Va, Da)
moved = gae(Rb, Va + P8 - P16, Db)
same = gae(Rb, Va, Db)
print(
    "보상 표준편차 8:",
    Ra.std().round(3),
    "16:",
    Rb.std().round(3),
    "| 이득 표준편차",
    A8.std().round(3),
)
print("가치망이 Φ만큼 옮겨 간 뒤 이득의 차이(최대)", np.abs(moved - A8).max().round(4))
print("가치망이 그대로일 때 이득의 차이(표준편차)", (same - A8).std().round(3))
print("Φ 평균", P8.mean().round(2), "표준편차", P8.std().round(2), "최솟값", P8.min().round(1))
quiet = np.abs(Ra) < 0.5
print(
    "HP 가치 8, 아무 일 없는 스텝의 Φ가 주는 점수 평균",
    ((1 - G) * -P8).mean().round(4),
    "(시간 벌점 -0.003)",
)
