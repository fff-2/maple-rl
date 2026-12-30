"""제단이 꼭 필요한 전투인가. 독과 쓰러진 잔영의 피해를 바꿔 가며, 제단을 쓸 때와 막았을 때의 승률을 잰다.

need_altar.py runs/<이름>/last.zip --mult 3 --tough 0.1:0.1 0.2:0.2    (초당 독 피해:닿을 때 피해)
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

ALTAR = 9


def fight(policy, n: int, seed: int, block: bool, **kwargs) -> list[dict]:
    size = policy.observation_space.shape[0]
    sim = maple_sim.VecSim(n, seed=seed, threads=2, **kwargs)
    obs, mask = sim.reset_batch(seed)
    ends = {}
    while len(ends) < n:
        if block:
            mask = mask.copy()
            mask[:, ALTAR] = False
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            action = heads(policy, o, m)[0].argmax(1).cpu().numpy()
        obs, _, _, mask, results = sim.step_batch(action.astype(np.int64))
        for e in results:
            ends.setdefault(e["env"], e)
    return list(ends.values())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--mult", type=float, default=3)
    p.add_argument("--skulls", type=int, default=2)
    p.add_argument("--random", type=float, default=1.0, help="실과 시작 자리를 무작위로 할 비율")
    p.add_argument("--tough", nargs="+", default=["0.1:0.1"])
    p.add_argument("--seed", type=int, default=3_530_000_000)
    p.add_argument("--no-block", action="store_true", help="제단을 막은 시험은 하지 않는다")
    args = p.parse_args()
    torch.set_num_threads(1)
    for model in args.models:
        policy = MaskablePPO.load(model, device="cuda").policy
        for tough in args.tough:
            mist, downed = map(float, tough.split(":"))
            out = []
            for block in (False, True)[: 1 if args.no_block else 2]:
                rows = fight(
                    policy,
                    args.n,
                    args.seed,
                    block,
                    damage_mult=args.mult,
                    skulls=(1.0, args.skulls),
                    random_threads=args.random,
                    random_start=args.random,
                    mist_damage=mist,
                    downed_damage=downed,
                )
                wins = [r for r in rows if r["outcome"] == "clear"]
                rate = len(wins) / len(rows)
                spread = 1.96 * (rate * (1 - rate) / len(rows)) ** 0.5
                dealt = 1 - np.mean([r["boss_hp"] for r in rows])
                line = f"승률 {rate:.1%}±{spread:.1%} 깎은 HP {dealt:.0%}"
                if block:
                    out.append(f"제단 막음 {line}")
                    continue
                late = np.mean([r["outcome"] == "timeout" for r in rows])
                line += f" 제단 {np.mean([r['purifies'] for r in rows]):.1f}번 시간 초과 {late:.0%}"
                if wins:
                    bare = np.mean([r["purifies"] == 0 for r in wins])
                    healed = np.mean([r["healed"] for r in wins])
                    line += f", 이긴 판: 제단 0번 {bare:.0%} 회복 {healed:.0%}"
                out.append(line)
            print(
                f"{model} {args.mult:g}배 해골 {args.skulls} 독 {mist:.0%}/초 잔영 {downed:.0%}: "
                + " | ".join(out),
                flush=True,
            )


if __name__ == "__main__":
    main()
