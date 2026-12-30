"""usage: ev.py seed episodes spec...   spec: name=mode:models(comma)  mode: g (greedy mean prob), l (greedy mean logprob), v (vote), s<T> (sample at temperature T from mean prob)"""

import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.dont_write_bytecode = True
import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

torch.set_num_threads(2)
OUT = "runs/"
cache = {}


def load(m):
    if m not in cache:
        r, _, w = m.partition("@")
        p = MaskablePPO.load(f"runs/{r}/{w or 'best'}.zip", device="cpu").policy
        L = [x for x in p.mlp_extractor.policy_net] + [p.action_net]
        assert p.observation_space.shape[0] == 140
        cache[m] = torch.nn.Sequential(*L).eval()
    return cache[m]


def run(seed, n, mode, models, mult=3.0):
    nets = [load(m) for m in models]
    g = torch.Generator().manual_seed(1)
    sim = maple_sim.VecSim(n, seed=seed, job="basic", damage_mult=mult, threads=2)
    obs, mask = sim.reset_batch(seed)
    res = {}
    live = np.arange(n)
    act = np.zeros(n, np.int64)
    ent = 0.0
    steps = 0
    dis = 0
    while len(res) < n:
        with torch.inference_mode():
            o = torch.from_numpy(np.ascontiguousarray(obs[live]))
            m = torch.from_numpy(np.ascontiguousarray(mask[live]))
            lp = [torch.log_softmax(k(o).masked_fill(~m, -1e8), 1) for k in nets]
            if mode[0] == "g":
                s = sum(x.exp() for x in lp)
                a = s.argmax(1)
            elif mode[0] == "l":
                a = sum(lp).argmax(1)
            elif mode[0] == "s":
                T = float(mode[1:])
                p = sum(x.exp() for x in lp) / len(lp)
                p = torch.softmax(torch.log(p + 1e-30) / T, 1) * m
                a = torch.multinomial(p, 1, generator=g)[:, 0]
            ent += float(-(lp[0].exp() * lp[0].clamp(min=-50)).sum())
            steps += len(live)
            if len(nets) > 1:
                dis += float((lp[0].argmax(1) != lp[1].argmax(1)).sum())
        act[:] = 0
        act[live] = a.numpy()
        obs, _, _, mask, ended = sim.step_batch(act)
        for e in ended:
            if e["env"] not in res:
                res[e["env"]] = (
                    e["outcome"] == "clear",
                    round(1 - e["boss_hp"], 4),
                    round(e["seconds"], 2),
                    e["deaths"],
                )
        if ended:
            live = np.array([i for i in range(n) if i not in res], dtype=np.int64)
    return [res[i] for i in range(n)], ent / steps, dis / steps


if __name__ == "__main__":
    seed, n = int(sys.argv[1]), int(sys.argv[2])
    for sp in sys.argv[3:]:
        name, _, r = sp.partition("=")
        mode, _, ms = r.partition(":")
        t = time.time()
        rows, ent, dis = run(seed, n, mode, ms.split(","), float(os.environ.get("MULT", "3")))
        c = np.array(rows, float)
        print(
            f"{name:22s} seed {seed:.0e} n={n} clear {c[:, 0].mean():.4f} dmg {c[:, 1].mean():.4f} sec {c[:, 2].mean():.0f} deaths {c[:, 3].mean():.2f} ent {ent:.3f} disagree {dis:.3f}  ({time.time() - t:.0f}s)",
            flush=True,
        )
        with open(OUT + "rows.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        "name": name,
                        "mode": mode,
                        "models": ms,
                        "seed": seed,
                        "n": n,
                        "mult": float(os.environ.get("MULT", "3")),
                        "rows": rows,
                    }
                )
                + "\n"
            )
