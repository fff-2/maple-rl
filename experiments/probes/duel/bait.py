import sys

import numpy as np
import torch
from maple_sim import DUEL_OBS, DuelVecSim

from duel import simple
from duel.export import load
from duel.train import pick

S = 29


def run(me, delay, n=1024, steps=1500, seed=5, neutral=4):
    """delay: 뛰어든 AI가 땅에 내린 것을 본 뒤 막기를 떼고 기본공격을 누르기까지의 판단(4틱). None이면 계속 막기만"""
    sim = DuelVecSim(n, seed=seed, bots=0, varied=0.0, threads=4)
    obs, _ = sim.reset_batch()
    act = np.zeros(2 * n, np.int64)
    landed = np.full(n, 99)
    wasair = np.zeros(n, bool)
    win = np.zeros(3)
    # 재는 것: AI가 가까이 뛰어내린 뒤 32틱 안의 첫 행동
    w_left = np.zeros(n, int)
    first = {"attack": 0, "heavy": 0, "guard": 0, "dash": 0, "none": 0}
    tot = 0
    swing = []
    clock = np.zeros(n, int)
    start = np.zeros((n, 2))
    np.zeros(n, bool)
    pa = np.zeros(n, bool)
    pc = np.full(n, -1)
    with torch.inference_mode():
        for t in range(steps):
            act[::2] = (
                pick(me.logits(torch.from_numpy(obs[::2]).cuda()).log_softmax(-1)).cpu().numpy()
            )
            o = obs[1::2]
            m, f, far = o[:, :S], o[:, S : 2 * S], o[:, 2 * S]
            air = f[:, 7] < 0.5
            land = wasair & ~air & (far < 0.26)
            landed = np.where(land, 0, landed + 1)
            wasair = air
            a = np.full(n, neutral)
            a = np.where(far > 0.3, 0, a)
            if delay is not None:
                a = np.where((landed >= delay) & (landed < delay + 3) & (m[:, 9 + 4] > -1), 10, a)
            chain = m[:, 25] > 0
            hurt = (f[:, 20] > 0) | (f[:, 21] > 0)
            a = np.where(chain, np.where(hurt, 10, 0), a)
            act[1::2] = a
            obs, _, _done, _, ep = sim.step_batch(act)
            for e in ep:
                win[e["winner"]] += 1
            now = obs[1::2][:, DUEL_OBS:]
            nm, nf, nfar = now[:, :S], now[:, S : 2 * S], now[:, 2 * S]
            na = nf[:, 7] < 0.5
            cast = np.where(nf[:, 9:15].max(1) > 0, nf[:, 9:15].argmax(1), -1)
            hp = np.stack([nm[:, 0], nf[:, 0]], 1) * 100
            dn = np.zeros(n, bool)
            dn[[e["env"] for e in ep]] = True
            clock[dn] = 0
            w_left[dn] = 0
            new = (
                pa
                & ~na
                & (nfar < 0.26)
                & (nf[:, 20] == 0)
                & (nm[:, 20] == 0)
                & ~dn
                & (w_left == 0)
                & (clock == 0)
                & (nm[:, 9 + 4] > 0.5)
            )
            w_left[new] = 9
            clock[new] = 18
            start[new] = hp[new]
            tot += new.sum()
            go = (w_left > 0) & ~new
            began = go & (cast != pc) & (cast >= 0)
            for c, k in (
                (0, "attack"),
                (1, "attack"),
                (2, "heavy"),
                (3, "dash"),
                (4, "guard"),
                (5, "dash"),
            ):
                first[k] += int((began & (cast == c)).sum())
            w_left[began] = 0
            end = go & ~began & (w_left == 1)
            first["none"] += int(end.sum())
            w_left[go & ~began] -= 1
            fin = clock == 1
            swing += list((start - hp)[fin])
            clock[clock > 0] -= 1
            pa = na
            pc = cast
    sw = np.array(swing)
    s = sum(first.values())
    return (
        win,
        tot,
        {k: round(v / max(s, 1), 2) for k, v in first.items()},
        sw.mean(0).round(1) if len(sw) else None,
    )


for p in sys.argv[1:]:
    me = simple.player(load(p)["net"], "cuda")
    print(p)
    for d in (None, 0, 1, 2, 3, 4, 6):
        w, tot, fr, sw = run(me, d)
        print(
            "  지연",
            d,
            "사람 승률 %.1f%%" % (100 * (w[1] + w[2] / 2) / w.sum()),
            int(w.sum()),
            "뛰어든 수",
            int(tot),
            fr,
            "[사람이 잃은, AI가 잃은 HP]",
            sw,
            flush=True,
        )
