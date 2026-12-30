"""미리 해 보기로 고친 장면이 어떤 장면인가.

fix_kind.py 모델.zip

고칠 장면마다 모든 행동을 새 난수로 다시 재서, 정책의 행동만 나쁜지(다른 행동은 대체로 나은지) 아니면 고른 행동만 좋은지 본다.
한 스텝 뒤에도 같은 행동이 좋은지로 답이 얼마나 이어지는지도 본다.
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

AT = {n: i for n, i, _ in maple_sim.obs_layout()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=768)
    p.add_argument("--warm", type=int, default=2500)
    p.add_argument("--seconds", type=float, default=50)
    p.add_argument("--threads", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    actor = pack([policy], "basic", 1.5)
    policy.to("cuda")
    sim = maple_sim.VecSim(args.n, seed=3_620_000_000, threads=args.threads, **GOAL)
    obs, mask = sim.reset_batch(3_620_000_000)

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
        first = sim.look_ahead(actor, at, 45, 2, seed << 32, may)
        row = np.arange(len(at))
        gain = first - first[row, a[at]][:, None]
        best = gain.argmax(1)
        hit = np.flatnonzero(gain[row, best] > 0.3)
        again = sim.look_ahead(actor, at[hit], 45, 8, (seed << 32) + 999, may[hit])
        g = again - again[np.arange(len(hit)), a[at[hit]]][:, None]
        for i, k in enumerate(hit):
            ok = np.isfinite(g[i]) & (np.arange(15) != a[at[k]])
            rows.append(
                (
                    g[i, best[k]],
                    np.median(g[i][ok]),
                    (g[i][ok] > 0.3).mean(),
                    ok.sum(),
                    again[i, a[at[k]]],
                    obs[at[k], AT["red_skulls"]] > 0,
                    obs[at[k], AT["thread_danger"] + 16] > 0,
                )
            )
        seed += 1
        for _ in range(7):
            obs, _, _, mask, _ = sim.step_batch(act().astype(np.int64))
    r = np.array(rows, float)
    sure = r[:, 0] > 0.3
    print(f"1차에서 나은 장면 {len(r)}, 다시 재도 나음 {sure.mean():.0%}")
    r = r[sure]
    print(
        f"고른 행동의 이득 평균 {r[:, 0].mean():.2f} 중앙 {np.median(r[:, 0]):.2f}, 나머지 행동의 이득 중앙값의 평균 {r[:, 1].mean():.2f}"
    )
    print(
        f"다른 행동 가운데 0.3점 넘게 나은 비율 평균 {r[:, 2].mean():.0%} (행동 {r[:, 3].mean():.1f}개)"
    )
    for name, k in (
        ("절반 넘는 행동이 나음(정책의 행동만 나쁨)", r[:, 2] > 0.5),
        ("몇몇만 나음", (r[:, 2] <= 0.5) & (r[:, 2] * r[:, 3] > 1.5)),
        ("고른 것 하나만 나음", r[:, 2] * r[:, 3] < 1.5),
    ):
        print(f"  {name}: {k.mean():.0%}, 이득의 {r[k, 0].sum() / r[:, 0].sum():.0%}")
    big = r[:, 0] > 3
    print(
        f"이득 3점 넘는 장면 {big.mean():.0%} (이득의 {r[big, 0].sum() / r[:, 0].sum():.0%}): 절반 넘는 행동이 나음 {(r[big, 2] > 0.5).mean():.0%}, 빨강 {r[big, 5].mean():.0%}, 자리에 실 {r[big, 6].mean():.0%}"
    )


if __name__ == "__main__":
    main()
