"""losses.py <모델> <전투 수> <무작위 실 비율>  해골 2개 전투에서 HP를 무엇에 잃고 어떻게 지는지 센다.

HP가 한 스텝에 줄어든 크기와 그때의 화면으로 나눈다. 독 안개 안에서 10% 이하로 줄면 안개로 본다.
"""

import sys
from collections import Counter

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

SEED = 3_300_000_000
AT = {n: i for n, i, _ in maple_sim.obs_layout()}


def main() -> None:
    torch.set_num_threads(1)
    name, n, share = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    policy = MaskablePPO.load(f"runs/{name}/best.zip", device="cuda").policy
    size = policy.observation_space.shape[0]
    sim = maple_sim.VecSim(
        n, seed=SEED, damage_mult=1.5, random_threads=share, skulls=(1.0, 2), threads=2
    )
    obs, mask = sim.reset_batch(SEED)
    alive, steps = np.ones(n, bool), 0
    lost, ends, seen = Counter(), Counter(), Counter()
    low = np.zeros(n, bool)
    while alive.any():
        o, m = (
            torch.as_tensor(obs, device=policy.device),
            torch.as_tensor(mask, device=policy.device),
        )
        with torch.no_grad():
            action = heads(policy, o[:, :size], m)[0].argmax(1).cpu().numpy()
        steps += alive.sum()
        seen["공격 고름"] += (action[alive] == 5).sum()
        seen["해골 2개인 시간"] += (np.rint(obs[alive, AT["green_skulls"]] * 5) == 2).sum()
        seen["해골 1개만 남은 시간"] += (
            np.rint((obs[alive, AT["green_skulls"]] + obs[alive, AT["red_skulls"]]) * 5) == 1
        ).sum()
        old = obs
        obs, _, done, mask, ended = sim.step_batch(action.astype(np.int64))
        after = obs.copy()
        for e in ended:
            after[e["env"]] = e["obs"]
            if alive[e["env"]]:
                red = np.rint(old[e["env"], AT["red_skulls"]] * 5)
                green = np.rint(old[e["env"], AT["green_skulls"]] * 5)
                how = "HP" if e["obs"][AT["respawn"]] > 0 else "실"
                how = (
                    e["outcome"]
                    if e["outcome"] != "deca_out"
                    else f"{how} (초록 {green:.0f} 빨강 {red:.0f}에서)"
                )
                ends[how] += 1
        drop = old[:, AT["hp_ratio"]] - after[:, AT["hp_ratio"]]
        drop = np.where(alive & (drop > 0.005), drop, 0)
        mist = old[:, AT["mist_danger"] + 16] > 0
        for i in np.flatnonzero(drop):
            d = drop[i]
            kind = (
                "안개"
                if mist[i] and d < 0.105
                else "10%짜리"
                if d < 0.15
                else "20~30%짜리"
                if d < 0.35
                else "50%짜리"
            )
            lost[kind] += d
        alive &= ~done
        low |= obs[:, AT["hp_ratio"]] < 0.3
    minutes = steps / 15 / 60
    total = sum(lost.values())
    print(
        f"{name} 무작위 {share:.0%}: 분당 잃은 HP {total / minutes:.0%}, 평균 {steps / 15 / n:.0f}초"
    )
    print("  " + ", ".join(f"{k} {v / minutes:.1%}/분" for k, v in lost.most_common()))
    print("  " + ", ".join(f"{k} {v / steps:.0%}" for k, v in seen.items()))
    print("  " + ", ".join(f"{k} {v / n:.0%}" for k, v in ends.most_common(8)), flush=True)


if __name__ == "__main__":
    main()
