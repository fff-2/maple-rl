"""모델에 '일부러 실을 맞고 제단으로 가기' 규칙을 덧씌운다. seek.py 모델 n 이름=hp,safe,altar ..."""

import os
import sys
import time

sys.path.insert(0, os.getcwd())
import maple_sim
import numpy as np
import torch

torch.set_num_threads(2)
from sb3_contrib import MaskablePPO

from evaluate import model_policy

at = {n: i for n, i, _ in maple_sim.obs_layout()}
W = 1792.0


def override(o, m, a, hp, safe, altar, max_skulls=5):
    a = a.copy()
    H = o[:, at["hp_ratio"]]
    g = np.round(o[:, at["green_skulls"]] * 5)
    r = np.round(o[:, at["red_skulls"]] * 5)
    need = np.ceil((g + r) / 2)
    c = np.round(o[:, at["candle_ratio"]] * need)
    left = need - c
    z = o[:, at["zones"] : at["zones"] + 24].reshape(-1, 4, 6)
    danger = (
        (z[:, :, 0] > 0) & (z[:, :, 1] * W < 60) & (z[:, :, 2] * W > -60) & (z[:, :, 5] < 0.9)
    ).any(1)
    sh = o[:, at["projectiles"] : at["projectiles"] + 20].reshape(-1, 4, 5)
    danger |= (
        (sh[:, :, 0] > 0) & (np.abs(sh[:, :, 1] * W) < 120) & (np.abs(sh[:, :, 2] * 600) < 200)
    ).any(1)
    if not safe:
        danger[:] = False
    up = o[:, at["altar_active"]] > 0
    want = (
        (H < hp)
        & ~up
        & (left > 0)
        & (g > left)
        & (g + r <= max_skulls)
        & (o[:, at["scythe_timer"]] * 150 > 20)
        & ~danger
    )
    t = o[:, at["threads"] : at["threads"] + 16].reshape(-1, 4, 4)
    ex = t[:, :, 0] > 0
    d = np.where(ex, np.abs(t[:, :, REL] * W), 1e9)
    k = d.argmin(1)
    i = np.arange(len(o))
    has = ex.any(1)
    rel = t[i, k, REL] * W
    s = want & has & (d[i, k] < 250)
    near = (
        ex
        & (np.abs(t[:, :, REL] * W) < 110)
        & (o[:, at["thread_immunity"]] == 0)[:, None]
        & (t[:, :, 3] < 0.8)
    ).any(1) & ~s
    mv = np.where(rel > 8, 2, np.where(rel < -8, 1, 0))
    a[s] = mv[s]
    if altar:
        go = up & ((H < 0.8) | (r > 0)) & ((~danger & ~near) | m[:, 9])
        ar = o[:, at["altar_rel_x"]] * W
        b = np.where(m[:, 9], 9, np.where(ar > 0, 2, 1))
        a[go] = b[go]
    a = np.where(m[i, a], a, 0)
    return a, s


REL = int(os.environ.get("REL", "1"))
if __name__ == "__main__":
    pol = model_policy(MaskablePPO.load(f"runs/{sys.argv[1]}/best.zip", device="cpu"))
    N = int(sys.argv[2])
    for sp in sys.argv[3:]:
        name, _, v = sp.partition("=")
        v = [float(x) for x in v.split(",")]
        t0 = time.time()
        s = maple_sim.VecSim(N, seed=3_000_000_000, damage_mult=3.0, threads=2)
        o, m = s.reset_batch(3_000_000_000)
        done = {}
        sk = 0
        n = 0
        while len(done) < N:
            a = np.asarray(pol(s, o, m), np.int64)
            if v[0] >= 0:
                a, q = override(o, m, a, v[0], v[1], v[2], v[3] if len(v) > 3 else 5)
                sk += q.mean()
            n += 1
            o, _, _, m, e = s.step_batch(a.astype(np.int64))
            for x in e:
                done.setdefault(x["env"], x)
        E = list(done.values())
        f = lambda k, E=E: np.mean([x[k] for x in E])
        print(
            f"{name:14s} 클리어 {np.mean([x['outcome'] == 'clear' for x in E]):.3f} 실 {f('thread_hits'):.2f} 정화 {f('purifies'):.2f} 회복 {f('healed'):.2f} 사망 {f('deaths'):.2f} 시간 {f('seconds'):.0f} 보스HP {f('boss_hp'):.3f} 규칙 {sk / n:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )
