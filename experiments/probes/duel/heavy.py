"""상대가 가까이서 막거나 서 있다가 불쑥 강공격을 쓸 때, 시작 순간 AI가 하던 것별로 AI가 어떻게 대응하는지"""

import sys

import numpy as np
import torch
from maple_sim import DUEL_OBS, DuelVecSim

from duel import simple
from duel.export import load
from duel.train import pick

S = 29


def run(me, late, n=1024, steps=1200, seed=11):
    sim = DuelVecSim(n, seed=seed, bots=0, varied=0.0, late=late, threads=4)
    obs, _ = sim.reset_batch()
    rng = np.random.default_rng(seed)
    act = np.zeros(2 * n, np.int64)
    t0 = np.full(n, -1)
    kind = np.zeros(n, int)
    hp0 = np.zeros((n, 2))
    res = np.zeros((3, 4), int)
    jumped = np.zeros(n, bool)
    pcast = np.full(n, -1)
    np.zeros((n, 2))
    with torch.inference_mode():
        for t in range(steps):
            act[::2] = (
                pick(me.logits(torch.from_numpy(obs[::2]).cuda()).log_softmax(-1)).cpu().numpy()
            )
            o = obs[1::2]
            far = o[:, 2 * S]
            a = np.where(far > 0.19, 0, np.where(rng.random(n) < 0.12, 11, 4))
            act[1::2] = a
            obs, _, _done, _, ep = sim.step_batch(act)
            now = obs[1::2][:, DUEL_OBS:]
            m, f, fa = now[:, :S], now[:, S : 2 * S], now[:, 2 * S]
            cast = np.where(m[:, 9:15].max(1) > 0, m[:, 9:15].argmax(1), -1)
            fc = np.where(f[:, 9:15].max(1) > 0, f[:, 9:15].argmax(1), -1)
            hp = np.stack([m[:, 0], f[:, 0]], 1) * 100
            dn = np.zeros(n, bool)
            dn[[e["env"] for e in ep]] = True
            t0[dn] = -1
            new = (cast == 2) & (pcast != 2) & ~dn & (fa < 0.2) & (f[:, 20] == 0) & (t0 < 0)
            air = f[:, 7] < 0.5
            kind[new] = np.where(air | np.isin(fc, [0, 1, 2, 3, 5]), 2, np.where(fc == 4, 1, 0))[
                new
            ]
            t0[new] = 0
            hp0[new] = hp[new]
            jumped[new] = False
            on = (t0 >= 0) & ~new
            t0[on] += 1
            jumped |= on & air
            hit = on & (hp[:, 1] <= hp0[:, 1] - 19)
            hurt = on & ~hit & (hp[:, 0] < hp0[:, 0] - 1)
            end = on & ~hit & ~hurt & (t0 >= 9)
            for k in range(3):
                q = kind == k
                res[k] += [
                    (hit & q).sum(),
                    (hurt & q).sum(),
                    (end & q & jumped).sum(),
                    (end & q & ~jumped).sum(),
                ]
            t0[hit | hurt | end] = -1
            pcast = cast
    return res


me = simple.player(load(sys.argv[1])["net"], "cuda")
print("늦음  AI가 하던 것: 강공격이 맞음 / 먼저 맞음(끊김) / 뛰어서 피함 / 그 밖에 피함 (표본)")
for late in ((11, 11), (15, 15), (18, 18), (11, 15), (14, 18)):
    r = run(me, late)
    print(
        late,
        *[
            f"{k} " + "/".join(f"{100 * x / max(v.sum(), 1):.0f}" for x in v) + f" ({v.sum()})"
            for k, v in zip(("서거나 걷기", "막기", "기술·공중"), r)
        ],
        flush=True,
    )
