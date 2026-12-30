"""제단을 얼마나 회복에 쓰는가. 제단을 푼 순간 직전의 HP와, 실에 맞은 순간의 HP를 센다.

altar_heal.py runs/<이름>/last.zip --mult 3
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
SEED = 3_520_000_000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--mult", type=float, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    size, n = policy.observation_space.shape[0], args.n
    sim = maple_sim.VecSim(
        n,
        seed=SEED,
        damage_mult=args.mult,
        skulls=(1.0, 2),
        random_threads=1.0,
        random_start=1.0,
        threads=2,
    )
    obs, mask = sim.reset_batch(SEED)
    alive, before, at_hit, ends = np.ones(n, bool), [], [], {}
    healed, entry = np.zeros(n), np.ones(n)
    while alive.any():
        old = {k: obs[:, AT[k]].copy() for k in ("green_skulls", "red_skulls", "hp_ratio")}
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            action = heads(policy, o, m)[0].argmax(1).cpu().numpy()
        obs, _, done, mask, results = sim.step_batch(action.astype(np.int64))
        for e in results:
            ends.setdefault(e["env"], e)
        on = alive & ~done
        red, green = obs[:, AT["red_skulls"]], obs[:, AT["green_skulls"]]
        hit = on & (red > old["red_skulls"])
        entry[hit] = old["hp_ratio"][hit]
        at_hit += list(entry[hit])
        pure = on & (red < old["red_skulls"]) & (green > old["green_skulls"])
        before += list(zip(entry[pure], old["hp_ratio"][pure], strict=True))
        healed[pure] += 1 - old["hp_ratio"][pure]
        alive &= ~done
    rows = [ends[i] for i in range(n)]
    hp = np.array(before)[:, 1]
    won = np.array([r["outcome"] == "clear" for r in rows])
    print(
        f"{args.model} {args.mult:g}배 {n}판 승률 {won.mean():.1%}: 제단 판당 {len(hp) / n:.1f}번, 회복한 HP 판당 {healed.mean():.0%}"
        f" (이긴 판 {healed[won].mean():.0%})\n"
        f"  제단을 풀기 직전 HP: 중앙값 {np.median(hp):.0%}, "
        + ", ".join(
            f"{a:.0%}~{b:.0%} {((hp >= a) & (hp < b + (b == 1))).mean():.0%}"
            for a, b in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
        )
        + f"\n  실에 맞을 때 HP 중앙값 {np.median(at_hit):.0%}, 50% 아래에서 맞은 비율 {np.mean(np.array(at_hit) < 0.5):.0%}"
    )


if __name__ == "__main__":
    main()
