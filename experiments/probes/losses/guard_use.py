"""무적기를 제때 쓰는가. 판당 쓴 횟수, 쓸 수 있던 시간, 실에 맞을 때 무적기가 있었는지를 센다.

guard_use.py 모델.zip --n 512
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
GUARD = maple_sim.ACTIONS.index("Guard")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--mult", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=3_600_000_000)
    args = p.parse_args()
    torch.set_num_threads(1)
    n = args.n
    for file in args.models:
        policy = MaskablePPO.load(file, device="cuda").policy
        size = policy.observation_space.shape[0]
        sim = maple_sim.VecSim(
            n, seed=args.seed, damage_mult=args.mult, skulls=(1.0, 2), random_threads=1.0, threads=3,
            random_start=1.0, mist_damage=0.2, downed_damage=0.2, gamma=0.9995, skull_lost=-16.0,
        )  # fmt: skip
        obs, mask = sim.reset_batch(args.seed)
        live, won = np.ones(n, bool), np.zeros(n, bool)
        used, ready, steps, hits, had, chance = 0, 0, 0, 0, 0, []
        near = np.zeros(n, bool)  # 방금 무적기를 쓸 수 있었는가
        red = obs[:, AT["red_skulls"]].copy()
        good = 0  # 쓴 뒤 2초 안에 실이 지나갔는가
        while live.any():
            with torch.no_grad():
                o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
                logits = heads(policy, o, m)[0]
                act = logits.argmax(1).cpu().numpy()
                chance.append(logits.softmax(-1)[:, GUARD].cpu().numpy()[live & mask[:, GUARD]])
            can = mask[:, GUARD] & live
            near = mask[:, GUARD].copy()
            used, ready, steps = (
                used + (can & (act == GUARD)).sum(),
                ready + can.sum(),
                steps + live.sum(),
            )
            seen = obs[:, AT["thread_danger"] + 16] > 0
            good += (can & (act == GUARD) & seen).sum()
            obs, _, _, mask, results = sim.step_batch(act.astype(np.int64))
            now = obs[:, AT["red_skulls"]]
            hit = live & (now > red)
            hits, had = hits + hit.sum(), had + (hit & near).sum()
            red = now.copy()
            for e in results:
                if live[e["env"]]:
                    live[e["env"]], won[e["env"]] = False, e["outcome"] == "clear"
        chance = np.concatenate(chance)
        print(
            f"{file}: 승률 {won.mean():.1%}, 무적기 판당 {used / n:.2f}번 (그중 머리 위에 실 {good / max(used, 1):.0%}),"
            f" 쓸 수 있던 시간 {ready / steps:.0%}, 실에 맞을 때 쓸 수 있었음 {had / max(hits, 1):.0%} ({hits / n:.1f}번 중),"
            f" 쓸 수 있을 때 고를 확률 평균 {chance.mean():.4f} 중앙값 {np.median(chance):.6f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
