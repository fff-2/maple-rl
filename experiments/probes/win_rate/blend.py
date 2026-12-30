"""모델 여럿이나 좌우를 뒤집은 화면의 행동 확률을 평균 내면 나아지는가. 목표 난도에서 같은 전투로 잰다.

blend.py A.zip B.zip --n 1024          모델마다 하나씩, 그리고 평균
blend.py A.zip --flip                  원래 화면과 뒤집은 화면의 평균도
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from core.mirror import Mirror
from methods.coach import GOAL
from tools.grow import heads


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--flip", action="store_true")
    p.add_argument("--seed", type=int, default=3_630_000_000)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    nets = [MaskablePPO.load(f, device="cuda").policy for f in args.models]
    size = nets[0].observation_space.shape[0]
    mirror = Mirror(size, "cuda")

    def chance(net, o, m, flip):
        if flip:
            return mirror.by_action(heads(net, mirror.obs(o), mirror.by_action(m))[0].softmax(-1))
        return heads(net, o, m)[0].softmax(-1)

    kinds = {f: [(k, False)] for k, f in enumerate(args.models)}
    if len(nets) > 1:
        kinds["모델 평균"] = [(k, False) for k in range(len(nets))]
    if args.flip:
        for k, f in enumerate(args.models):
            kinds[f"{f} + 뒤집기"] = [(k, False), (k, True)]
        if len(nets) > 1:
            kinds["모두 + 뒤집기"] = [(k, f) for k in range(len(nets)) for f in (False, True)]
    for name, parts in kinds.items():
        sim = maple_sim.VecSim(args.n, seed=args.seed, threads=args.threads, **GOAL)
        obs, mask = sim.reset_batch(args.seed)
        ends = {}
        while len(ends) < args.n:
            with torch.no_grad():
                o = torch.as_tensor(obs[:, :size], device="cuda")
                m = torch.as_tensor(mask, device="cuda")
                act = sum(chance(nets[k], o, m, f) for k, f in parts).argmax(1).cpu().numpy()
            obs, _, _, mask, done = sim.step_batch(act.astype(np.int64))
            for e in done:
                ends.setdefault(e["env"], e)
        won = np.mean([e["outcome"] == "clear" for e in ends.values()])
        hits = np.mean([e["thread_hits"] for e in ends.values()])
        print(
            f"{name}: {won:.1%}±{1.96 * (won * (1 - won) / args.n) ** 0.5:.1%}, 실 {hits:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
