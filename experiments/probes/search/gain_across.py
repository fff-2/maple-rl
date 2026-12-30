"""미리 해 보기로 찾은 더 나은 행동은, 뒤를 다른 정책이 이어도 나은가.

gain_across.py 찾는모델.zip 이을모델.zip ...
이득이 정책마다 다르면 화면만 보고 배울 수 있는 답이 아니다. 고칠 장면은 앞 난수로 고르고 새 난수 16번으로 다시 잰다.
"""

import argparse
import time

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from methods.coach import GOAL, GUARD, danger
from tools.export_actor import pack
from tools.grow import heads


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--n", type=int, default=768)
    p.add_argument("--warm", type=int, default=2500)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    nets = [MaskablePPO.load(f, device="cuda").policy for f in args.models]
    actors = [pack([net], "basic", 1.5) for net in nets]
    policy = nets[0].to("cuda")
    sim = maple_sim.VecSim(args.n, seed=3_650_000_000, threads=args.threads, **GOAL)
    obs, mask = sim.reset_batch(3_650_000_000)

    def act():
        with torch.no_grad():
            o, m = torch.as_tensor(obs, device="cuda"), torch.as_tensor(mask, device="cuda")
            return heads(policy, o, m)[0].argmax(1).cpu().numpy()

    for _ in range(args.warm):
        obs, _, _, mask, _ = sim.step_batch(act().astype(np.int64))
    start, seed, rows = time.time(), 1, []
    rng = np.random.default_rng(0)
    while time.time() - start < args.seconds:
        a = act()
        at = np.flatnonzero(danger(obs) & (mask.sum(1) > 1))
        at = rng.choice(at, min(250, len(at)), replace=False)
        may = np.ones((len(at), 15), bool)
        may[:, GUARD] = a[at] == GUARD
        first = sim.look_ahead(actors[0], at, 45, 2, seed << 32, may)
        row = np.arange(len(at))
        gain = first - first[row, a[at]][:, None]
        best = gain.argmax(1)
        hit = np.flatnonzero(gain[row, best] > 0.3)
        two = np.zeros((len(hit), 15), bool)
        two[np.arange(len(hit)), best[hit]] = two[np.arange(len(hit)), a[at[hit]]] = True
        got = []
        for actor in actors:
            q = sim.look_ahead(actor, at[hit], 45, 16, (seed << 32) + 999, two)
            k = np.arange(len(hit))
            got.append(q[k, best[hit]] - q[k, a[at[hit]]])
        rows.append(np.stack(got, 1))
        seed += 1
        for _ in range(7):
            obs, _, _, mask, _ = sim.step_batch(act().astype(np.int64))
    r = np.concatenate(rows)
    err = r.std(0) / len(r) ** 0.5 * 1.96
    print(f"고칠 장면 {len(r)}")
    for k, name in enumerate(args.models):
        print(
            f"  {name}: 이득 {r[:, k].mean():.2f}±{err[k]:.2f}, 0.3점 넘음 {(r[:, k] > 0.3).mean():.0%}, "
            f"처음 모델에서 0.3점 넘는 장면의 이득 {r[r[:, 0] > 0.3, k].mean():.2f}, "
            f"3점 넘는 장면의 이득 {r[r[:, 0] > 3, k].mean():.2f}"
        )


if __name__ == "__main__":
    main()
