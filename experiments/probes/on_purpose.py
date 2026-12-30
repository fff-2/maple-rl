"""실에 일부러 맞는가, 못 피하는가. 맞기 전 1.3초(궤적이 보이는 동안)를 되짚어 맞은 때의 HP별로 나눈다.

on_purpose.py runs/<이름>/last.zip --mult 3

- 걸어 들어감: 안전하던 자리에서 스스로 위험한 자리로 옮겼고, 떠난 자리는 아직 안전했다
- 안 나옴: 발밑이 위험해진 뒤 걸어서 나갈 시간이 있었는데 나가지 않았다
- 못 나옴: 나갈 시간이 모자랐다 (시전, 경직, 가까운 안전한 자리가 멂)
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
SEED, BACK, CELLS, MID, GAP, STEP = 3_500_000_000, 20, 33, 16, 28.0, 200 / 15


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=384)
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
    alive = np.ones(n, bool)
    cells = np.zeros((BACK, n, CELLS), np.float32)
    xs, free = np.zeros((BACK, n), np.float32), np.zeros((BACK, n), bool)
    rows = []
    while alive.any():
        cells, xs, free = np.roll(cells, -1, 0), np.roll(xs, -1, 0), np.roll(free, -1, 0)
        cells[-1] = obs[:, AT["thread_danger"] : AT["thread_danger"] + CELLS]
        xs[-1], free[-1] = (obs[:, AT["player_x"]] + 1) * 896, mask[:, 1] | mask[:, 2]
        red, hp = obs[:, AT["red_skulls"]].copy(), obs[:, AT["hp_ratio"]].copy()
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            action = heads(policy, o, m)[0].argmax(1).cpu().numpy()
        obs, _, done, mask, _ = sim.step_batch(action.astype(np.int64))
        alive &= ~done
        for i in np.flatnonzero(alive & (obs[:, AT["red_skulls"]] > red)):
            under = cells[:, i, MID] > 0
            since = BACK - 1
            while since > 0 and under[since - 1]:
                since -= 1
            kind = "못 나옴"
            if since > 0 and under[since]:
                left = MID + round((xs[since - 1, i] - xs[since, i]) / GAP)
                if left != MID and 0 <= left < CELLS and cells[since, i, left] == 0:
                    kind = "걸어 들어감"
            if kind == "못 나옴":
                for t in range(since, BACK):
                    safe = np.flatnonzero(cells[t, i] == 0)
                    away = np.abs(safe - MID).min() * GAP if len(safe) else 1e9
                    if away <= free[t:, i].sum() * STEP * 0.8 and away > 0:
                        kind = "안 나옴"
                        break
            rows.append((hp[i], kind))
    print(f"{args.model} {args.mult:g}배 {n}판, 이어서 싸운 {len(rows)}번")
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01), (0, 1.01)):
        part = [k for h, k in rows if lo <= h < hi]
        if part:
            shares = ", ".join(
                f"{k} {part.count(k) / len(part):.0%}"
                for k in ("걸어 들어감", "안 나옴", "못 나옴")
            )
            print(f"  HP {lo:.0%}~{min(hi, 1):.0%} ({len(part)}번): {shares}")


if __name__ == "__main__":
    main()
