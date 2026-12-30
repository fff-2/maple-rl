"""해골이 하나가 되는 까닭(낫, 부활)과 그 뒤의 승률, 낫을 피하는지, 실에 맞는 순간 가치망이 손해로 보는지 잰다.

one_skull.py runs/<이름>/last.zip --mult 1.5 --tough 0.2 0.2
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
SEED, GAMMA = 3_550_000_000, 0.9995


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--mult", type=float, default=1.5)
    p.add_argument("--tough", type=float, nargs=2, default=(0.2, 0.2))
    p.add_argument("--skull-lost", type=float, default=-16)
    p.add_argument("--damage-reward", type=float)
    args = p.parse_args()
    torch.set_num_threads(1)
    n = args.n
    policy = MaskablePPO.load(args.model, device="cuda").policy
    size = policy.observation_space.shape[0]
    extra = {} if args.damage_reward is None else {"damage_reward": args.damage_reward}
    sim = maple_sim.VecSim(
        n, seed=SEED, damage_mult=args.mult, skulls=(1.0, 2), random_threads=1.0,
        random_start=1.0, threads=2, mist_damage=args.tough[0], downed_damage=args.tough[1],
        gamma=GAMMA, skull_lost=args.skull_lost, **extra,
    )  # fmt: skip
    scale = Path(args.model).with_name("scale.json")
    unit = json.loads(scale.read_text()) if scale.exists() else {}
    var = unit.get("var", 1.0)
    obs, mask = sim.reset_batch(SEED)
    alive = np.ones(n, bool)
    one = np.full(n, "", object)  # 하나가 된 까닭
    ends, why, swings, values = {}, Counter(), Counter(), {1: [], 2: []}
    hits: list[tuple[float, float]] = []
    names = ("green_skulls", "red_skulls", "hp_ratio", "scythe_timer")

    def look(obs):
        return {k: obs[:, AT[k]].copy() for k in names}

    def think(obs, mask):
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            logits, v = heads(policy, o, m)[:2]
        return logits.argmax(1).cpu().numpy(), v.flatten().cpu().numpy()

    now, step = look(obs), 0
    action, value = think(obs, mask)
    while alive.any():
        old, old_value = now, value
        obs, reward, done, mask, results = sim.step_batch(action.astype(np.int64))
        for e in results:
            ends.setdefault(e["env"], e)
        now = look(obs)
        action, value = think(obs, mask)
        on = alive & ~done
        g0, r0 = (np.rint(old[k] * 5) for k in ("green_skulls", "red_skulls"))
        g1, r1 = (np.rint(now[k] * 5) for k in ("green_skulls", "red_skulls"))
        swing = on & (now["scythe_timer"] > old["scythe_timer"] + 0.1)
        swings["모두"] += swing.sum()
        swings["빨강을 잃음"] += (swing & (r0 > 0)).sum()
        lost = on & (g1 + r1 < g0 + r0)
        for i in np.flatnonzero(lost & (one == "")):
            one[i] = "낫" if swing[i] else "부활"
            why[one[i]] += 1
        for i in np.flatnonzero(on & (r1 > r0)):
            hits.append(
                (old["hp_ratio"][i], reward[i] / var**0.5 + GAMMA * value[i] - old_value[i])
            )
        if step % 30 == 0:
            for k in (1, 2):
                values[k] += list(value[on & (g1 == k) & (r1 == 0)])
        alive &= ~done
        step += 1
    won = np.array([ends[i]["outcome"] == "clear" for i in range(n)])
    print(f"{args.model} {args.mult:g}배 {n}판 승률 {won.mean():.1%}")
    for k in ("", "낫", "부활"):
        on = one == k
        if on.any():
            print(
                f"  {'해골 둘을 지킴' if not k else k + '으로 하나가 됨'} {on.sum()}판: 승률 {won[on].mean():.1%}"
            )
    print(
        f"  낫 {swings['모두']}번 가운데 빨강을 잃음 {swings['빨강을 잃음'] / max(swings['모두'], 1):.1%}"
    )
    hp, td = np.array(hits).T
    for a, b in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
        on = (hp >= a) & (hp < b)
        spread = td[on].std() / max(on.sum(), 1) ** 0.5
        print(
            f"  HP {a:.0%}~{min(b, 1):.0%}에서 맞는 순간의 예상과 차이 {td[on].mean():+.3f}±{spread:.3f} ({on.sum()}번)"
        )
    print(
        "  평균 가치: " + ", ".join(f"해골 {k}개 {np.mean(v):.3f}" for k, v in values.items() if v)
    )


if __name__ == "__main__":
    main()
