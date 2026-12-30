"""목표 난도에서 실에 맞는 순간을 나눠 센다. 다른 실이 처음 보인 때부터 맞을 때까지 무엇을 하고 있었는가.

hit_moment.py 모델.zip --n 256
"""

import argparse
from collections import Counter

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from methods.coach import GOAL
from tools.grow import heads

AT = {n: (i, k) for n, i, k in maple_sim.obs_layout()}
BACK = 20  # 예고가 약 1.3초(20스텝)
A = maple_sim.ACTIONS


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=256)
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    n, size = args.n, policy.observation_space.shape[0]
    sim = maple_sim.VecSim(n, seed=3_640_000_000, threads=3, **GOAL)
    obs, mask = sim.reset_batch(3_640_000_000)
    danger, cells = AT["thread_danger"]
    live, before, rows = np.ones(n, bool), np.zeros(n), []
    past = np.zeros((BACK, n, 6), np.float32)
    while live.any():
        with torch.no_grad():
            o, m = (
                torch.as_tensor(obs[:, :size], device="cuda"),
                torch.as_tensor(mask, device="cuda"),
            )
            prob = heads(policy, o, m)[0].softmax(-1)
            top, act = prob.max(1)
        act, top = act.cpu().numpy(), top.cpu().numpy()
        row = obs[:, danger : danger + cells]
        away = np.where(row == 0, np.abs(np.arange(cells) - cells // 2), 99).min(1)
        free = mask[:, 1] | mask[:, 2]
        air = obs[:, AT["is_grounded"][0]] < 0.5
        past = np.roll(past, -1, 0)
        past[-1] = np.stack([free, air, row[:, cells // 2], away, act, top], 1)
        obs, _, _, mask, done = sim.step_batch(act.astype(np.int64))
        for e in done:
            live[e["env"]] = False
        red = obs[:, AT["red_skulls"][0]]
        rows += [past[:, i].copy() for i in np.flatnonzero(live & (red > before))]
        before = red.copy()
    r = np.array(rows)
    last, half = r[:, -1], r[:, -8]
    air, stuck = last[:, 1] > 0, last[:, 0] == 0
    print(f"{n}판에서 {len(r)}번 맞음 (끝나는 피격은 뺌)")
    for name, k in (
        ("묶이거나 시전 중", stuck),
        ("자유롭게 공중", ~stuck & air),
        ("자유롭게 땅", ~stuck & ~air),
    ):
        print(f"  맞을 때 {name}: {k.mean():.0%}")
        if k.sum() < 20:
            continue
        t = np.where((r[k][:, :, 2] > 0).any(1), (r[k][:, :, 2] > 0).argmax(1), BACK)
        print(
            f"    0.5초 전 발밑에 경고 {np.mean(half[k, 2] > 0):.0%}, 0.5초 전 안전한 칸까지 {np.mean(half[k, 3]):.1f}칸(28px), 3칸 밖 {np.mean(half[k, 3] > 3):.0%}"
        )
        print(
            f"    마지막 0.5초의 확신(가장 큰 확률) 평균 {r[k][:, -8:, 5].mean():.2f}, 경고가 처음 든 때 맞기 {np.mean(BACK - t) / 15:.2f}초 전"
        )
        print(
            f"    마지막 0.5초의 행동 {[(A[int(a)], f'{c / k.sum() / 8:.0%}') for a, c in Counter(r[k][:, -8:, 4].ravel()).most_common(5)]}"
        )


if __name__ == "__main__":
    main()
