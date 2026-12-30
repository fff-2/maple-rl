"""제단이 꼭 필요한 전투인가. 독과 쓰러진 잔영의 피해를 바꿔 가며, 제단을 쓸 때와 막았을 때의 승률을 잰다.

need_altar.py runs/<이름>/last.zip --mult 3 --tough 0.1:0.1 0.2:0.2    (초당 독 피해:닿을 때 피해)
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from grow import heads

SEED, ALTAR = 3_530_000_000, 9


def fight(policy, n: int, block: bool, **kwargs) -> list[dict]:
    size = policy.observation_space.shape[0]
    sim = maple_sim.VecSim(n, seed=SEED, threads=2, **kwargs)
    obs, mask = sim.reset_batch(SEED)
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
    args = p.parse_args()
    torch.set_num_threads(1)
    for model in args.models:
        policy = MaskablePPO.load(model, device="cuda").policy
        for tough in args.tough:
            mist, downed = map(float, tough.split(":"))
            out = []
            for block in (False, True):
                rows = fight(
                    policy,
                    args.n,
                    block,
                    damage_mult=args.mult,
                    skulls=(1.0, args.skulls),
                    random_threads=args.random,
                    random_start=args.random,
                    mist_damage=mist,
                    downed_damage=downed,
                )
                won = np.mean([r["outcome"] == "clear" for r in rows])
                dealt = 1 - np.mean([r["boss_hp"] for r in rows])
                used = np.mean([r["purifies"] for r in rows])
                out.append(
                    f"{'제단 막음' if block else '그대로'} 승률 {won:.1%} 깎은 HP {dealt:.0%}"
                    + ("" if block else f" 제단 {used:.1f}번")
                )
            print(
                f"{model} {args.mult:g}배 해골 {args.skulls} 독 {mist:.0%}/초 잔영 {downed:.0%}: "
                + " | ".join(out),
                flush=True,
            )


if __name__ == "__main__":
    main()
