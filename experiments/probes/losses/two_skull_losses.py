"""해골 2개 전투에서 빨간 해골이 생긴 뒤 어떻게 되는지, 왜 지는지 잰다.

two_skull_losses.py runs/<이름>/last.zip --mult 3
"""

import argparse
from collections import Counter

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
SEED = 3_490_000_000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--mult", type=float, default=3)
    p.add_argument("--tough", type=float, nargs=2, default=(0.1, 0.1), metavar=("독", "잔영"))
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    size = policy.observation_space.shape[0]
    sim = maple_sim.VecSim(
        args.n, seed=SEED, damage_mult=args.mult, skulls=(1.0, 2),
        random_threads=1.0, random_start=1.0, threads=2,
        mist_damage=args.tough[0], downed_damage=args.tough[1],
    )  # fmt: skip
    obs, mask = sim.reset_batch(SEED)
    alive, last = (
        np.ones(args.n, bool),
        {k: obs[:, AT[k]].copy() for k in ("green_skulls", "red_skulls", "hp_ratio")},
    )
    since, entry = np.full(args.n, -1), np.zeros(args.n)
    hits = np.zeros(args.n, int)
    ends, waits, entries, final, step = Counter(), {}, [], Counter(), 0
    hit_hp, steps, red_steps = [], 0, 0
    while alive.any():
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            action = heads(policy, o, m)[0].argmax(1).cpu().numpy()
        was = alive.copy()
        obs, _, done, mask, results = sim.step_batch(action.astype(np.int64))
        step += 1
        end = {e["env"]: e for e in results}
        steps += was.sum()
        red_steps += (since[was] >= 0).sum()
        for i in np.flatnonzero(was):
            now = end[i]["obs"] if i in end else obs[i]
            green, red, hp = (now[AT[k]] for k in ("green_skulls", "red_skulls", "hp_ratio"))
            how = None
            if i in end and end[i]["outcome"] != "clear":
                by_thread = end[i]["thread_hits"] > hits[i]  # 마지막 한 번은 관측으로 세지 못했다
                how = (
                    "시간 초과"
                    if end[i]["outcome"] == "timeout"
                    else "실"
                    if by_thread
                    else "HP가 0"
                )
                final[(how, "빨간 해골이 있을 때" if since[i] >= 0 else "없을 때")] += 1
            elif i in end:
                how = "클리어"
            elif since[i] >= 0 and red < last["red_skulls"][i]:
                how = "제단" if green > last["green_skulls"][i] else "낫"
            hits[i] += red > last["red_skulls"][i]
            if since[i] < 0 and red > last["red_skulls"][i]:
                since[i], entry[i] = step, last["hp_ratio"][i]
                hit_hp.append(entry[i])
            elif since[i] >= 0 and how:
                ends[how] += 1
                waits.setdefault(how, []).append((step - since[i]) / 15)
                entries.append((entry[i], how))
                since[i] = -1
            last["green_skulls"][i], last["red_skulls"][i], last["hp_ratio"][i] = green, red, hp
        alive &= ~done
    total = sum(ends.values())
    print(
        f"{args.model} {args.mult:g}배 {args.n}판, 실에 맞을 때 HP 중앙값 {np.median(hit_hp):.0%}, 빨간 해골이 있던 시간 {red_steps / steps:.0%}"
    )
    print(
        "  빨간 해골의 끝:",
        ", ".join(
            f"{k} {v / total:.1%}({np.median(waits[k]):.1f}초)" for k, v in ends.most_common()
        ),
    )
    lost = sum(final.values())
    print(
        "  진 까닭:",
        ", ".join(f"{a} {b} {v / lost:.0%}" for (a, b), v in final.most_common()),
        f"(진 판 {lost})",
    )
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
        part = [h for e, h in entries if lo <= e < hi]
        if part:
            print(
                f"  HP {lo:.0%}~{min(hi, 1):.0%}에서 맞음 {len(part)}번: 제단 {part.count('제단') / len(part):.1%}"
            )


if __name__ == "__main__":
    main()
