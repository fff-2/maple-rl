"""새 익스트림에서 시작 해골 수마다의 승률과, 제단을 막았을 때의 승률을 함께 잰다. 원래 규칙(하드)도 잰다.

by_skulls.py 모델.zip --seed 3700000000
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

ALTAR = 9
HARD = {
    "random_threads": 1.0,
    "random_start": 1.0,
    "mist_damage": 0.3,
    "downed_damage": 0.2,
    "hit_damage": 1.5,
}
# (이름, 판 수, 제단을 막는가, 규칙)
CASES = [("해골 5개", 2048, False, HARD), ("해골 5개, 제단 막음", 512, True, HARD)]
for k in (4, 3, 2):
    rules = {**HARD, "skulls": (1.0, k)}
    CASES += [(f"해골 {k}개", 1024, False, rules), (f"해골 {k}개, 제단 막음", 512, True, rules)]
CASES.append(("원래 규칙 (하드, 해골 5개)", 1024, False, {}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--seed", type=int, default=3_700_000_000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--damage-mult", type=float, default=1.5)
    p.add_argument(
        "--quick", action="store_true", help="해골 4, 3, 2개만 512판씩, 제단은 막지 않음"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    # 관측과 행동이 적던 예전 모델은 앞부분만 쓴다.
    n_obs, n_act = policy.observation_space.shape[0], policy.action_space.n
    live = []
    cases = CASES
    if args.quick:
        cases = [(c[0], 512, *c[2:]) for c in CASES if "skulls" in c[3] and not c[2]]
    for name, n, block, rules in cases:
        sim = maple_sim.VecSim(
            n, seed=args.seed, threads=args.threads, damage_mult=args.damage_mult, **rules
        )
        live.append([name, n, block, sim, *sim.reset_batch(args.seed), {}])
    while live:
        masks = [np.array(c[5]) for c in live]
        for c, mask in zip(live, masks, strict=True):
            if c[2]:
                mask[:, ALTAR] = False
        with torch.no_grad():
            obs = torch.as_tensor(np.concatenate([c[4] for c in live])[:, :n_obs], device="cuda")
            mask = torch.as_tensor(np.concatenate(masks)[:, :n_act], device="cuda")
            acts = heads(policy, obs, mask)[0].argmax(1).cpu().numpy().astype(np.int64)
        for c, act in zip(live, np.split(acts, np.cumsum([c[1] for c in live])[:-1]), strict=True):
            c[4], _, _, c[5], done = c[3].step_batch(act)
            for e in done:
                c[6].setdefault(e["env"], e)
        for name, n, _, _, _, _, ends in [c for c in live if len(c[6]) == c[1]]:
            won = np.array([e["outcome"] == "clear" for e in ends.values()])
            altar = np.array([e["purifies"] for e in ends.values()])
            late = np.mean([e["outcome"] == "timeout" for e in ends.values()])
            w, z = won.mean(), 1.96
            mid, half = w + z * z / 2 / n, z * (w * (1 - w) / n + z * z / 4 / n / n) ** 0.5
            low, high = ((mid + s * half) / (1 + z * z / n) for s in (-1, 1))
            print(
                f"{name}: {w:.1%} ({low:.1%}~{high:.1%}, {n}판), 제단 {altar.mean():.2f}번, "
                f"이긴 판 중 제단 0번 {np.mean(altar[won] == 0):.0%}, 시간 초과 {late:.0%}",
                flush=True,
            )
        live = [c for c in live if len(c[6]) < c[1]]


main()
