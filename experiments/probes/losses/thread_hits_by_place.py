"""thread_hits_by_place.py <모델> <전투 수> <무작위 실 비율> <규칙|none>  서 있는 자리마다 실 다발 하나에 맞는 비율.

실이 떨어지기 시작할 때(가장 급한 실의 판정이 막 시작됨)의 자리로 나눈다. 해골 5개로 시작하고, 일부러 맞는 장면은 빼고 센다.
"""

import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from methods.altar_rule import AltarRule
from tools.grow import heads

SEED = 3_300_000_000
AT = {n: i for n, i, _ in maple_sim.obs_layout()}
EDGES = (0, 150, 400, 900, 1400, 1642, 1792)


def main() -> None:
    torch.set_num_threads(1)
    name, n, share, text = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    policy = MaskablePPO.load(f"runs/{name}/best.zip", device="cuda").policy
    size = policy.observation_space.shape[0]
    values = dict(p.split("=") for p in text.split(",")) if text != "none" else {}
    rule = AltarRule(**{k: float(v) for k, v in values.items()}) if values else None
    sim = maple_sim.VecSim(n, seed=SEED, damage_mult=1.5, random_threads=share, threads=3)
    obs, mask = sim.reset_batch(SEED)
    alive = np.ones(n, bool)
    seen, hits = np.zeros(len(EDGES) - 1), np.zeros(len(EDGES) - 1)
    # 다발마다 [시작한 자리, 맞았는가]. 실이 화면에서 사라지면 끝낸다
    place, struck = np.full(n, -1), np.zeros(n, bool)
    before = np.zeros(n)
    while alive.any():
        o, m = (
            torch.as_tensor(obs, device=policy.device),
            torch.as_tensor(mask, device=policy.device),
        )
        with torch.no_grad():
            action = heads(policy, o[:, :size], m)[0].argmax(1)
            if rule:
                action = rule(o, m, action)[0]
        obs, _, done, mask, _ = sim.step_batch(action.cpu().numpy().astype(np.int64))
        alive &= ~done
        falling = obs[:, AT["threads"]] > 0
        red = np.rint(obs[:, AT["red_skulls"]] * 5)
        x = (obs[:, AT["player_x"]] + 1) * 896
        free = obs[:, AT["thread_immunity"]] <= 0
        start = alive & falling & (place < 0) & free
        place[start] = np.searchsorted(EDGES, x[start], side="right") - 1
        struck |= (place >= 0) & (red > before)
        end = (place >= 0) & (~falling | ~alive)
        for p, s in zip(place[end].clip(0, len(EDGES) - 2), struck[end], strict=True):
            seen[p] += 1
            hits[p] += s
        place[end], struck[end] = -1, False
        before = red
    cells = " | ".join(
        f"{a}~{b}: {h / max(s, 1):5.1%} ({int(s)})"
        for a, b, h, s in zip(EDGES, EDGES[1:], hits, seen, strict=False)
    )
    print(
        f"{name} 무작위 {share:.0%} {text}: 전체 {hits.sum() / seen.sum():.1%} | {cells}",
        flush=True,
    )


if __name__ == "__main__":
    main()
