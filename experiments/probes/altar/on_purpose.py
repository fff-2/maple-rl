"""실에 어떻게 맞는가. 경고가 뜬 뒤 맞을 때까지를 되짚어, 맞은 때의 HP별로 나눈다.

on_purpose.py runs/<이름>/last.zip --mult 3

자리마다의 위험은 화면에 보이는 실의 위치와 기울기로 직접 계산한다(땅에 선 몸 기준, 칸으로 어림하지 않는다).
- 들어감: 이미 경고가 떠 있는 자리로 스스로 옮겼다 (걷기, 점프, 대시)
- 밀려남: 경직된 채 경고가 떠 있는 자리로 옮겨졌다
- 안 나감: 있는 자리에 경고가 떴고, 움직일 수 있는 시간만으로도 걸어 나갈 수 있었다
- 묶임: 걸어 나갈 시간은 있었지만 공격이나 경직 때문에 그만큼 움직일 수 없었다
- 못 나감: 처음부터 묶이지 않았어도 걸어서는 늦었다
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

AT = {n: (i, k) for n, i, k in maple_sim.obs_layout()}
SEED, BACK, WALK = 3_500_000_000, 24, 200 / 15
HALF, TALL, PAD = 20.0, 70.0, 6.0
KINDS = ("들어감", "밀려남", "안 나감", "묶임", "못 나감")


def lines(obs: np.ndarray, top: float) -> np.ndarray:
    """보이는 실의 (존재, 바닥에서의 x, 기울기)."""
    parts = [obs[:, i : i + k] for i, k in (AT["threads"], AT["threads_far"])]
    t = np.concatenate(parts, 1).reshape(len(obs), -1, 4)
    x, y = (obs[:, AT["player_x"][0]] + 1) * 896, np.maximum(obs[:, AT["player_y"][0]] * 600, 0)
    lean = t[..., 2] * 1792
    foot = x[:, None] + t[..., 1] * 1792 - lean * np.minimum(y / top, 1)[:, None]
    return np.stack([t[..., 0], foot, lean], -1)


def danger(line: np.ndarray, x: np.ndarray, top: float) -> np.ndarray:
    """`x`들에 서 있으면 보이는 실에 닿는가."""
    seen = line[line[:, 0] > 0]
    end = seen[:, 1] + seen[:, 2] * (TALL + PAD) / top
    low, high = np.minimum(seen[:, 1], end), np.maximum(seen[:, 1], end)
    x = np.atleast_1d(x)[:, None]
    return ((low < x + HALF + PAD) & (high > x - HALF - PAD)).any(1)


def judge(line, xs, free, stun, top: float) -> str:
    under = [danger(line[t], xs[t], top)[0] for t in range(BACK)]
    since = BACK - 1
    while since > 0 and under[since - 1]:
        since -= 1
    if (
        since > 0
        and abs(xs[since] - xs[since - 1]) > 1
        and danger(line[since - 1], xs[since], top)[0]
    ):
        return "밀려남" if stun[since - 1] else "들어감"
    places = np.arange(HALF, 1792 - HALF, 4.0)
    safe = places[~danger(line[since], places, top)]
    away = np.abs(safe - xs[since]).min() if len(safe) else 1e9
    if away <= free[since:].sum() * WALK:
        return "안 나감"
    return "묶임" if away <= (BACK - since) * WALK else "못 나감"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=384)
    p.add_argument("--mult", type=float, default=3)
    args = p.parse_args()
    boss = json.loads((Path(__file__).parents[3] / "sim/data/boss_verus_hilla.json").read_text())
    top = float(boss["gimmick"]["threads"]["top"])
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
    alive, hits, past, rows, checked, steps = np.ones(n, bool), np.zeros(n, int), [], [], [], 0
    while alive.any():
        x = (obs[:, AT["player_x"][0]] + 1) * 896
        line = lines(obs, top)
        past = [
            *past[-BACK + 1 :],
            (line, x, mask[:, 1] | mask[:, 2], obs[:, AT["action_state"][0] + 5] > 0),
        ]
        i = steps % n
        if alive[i]:  # 직접 계산한 위험이 관측의 위험과 같은가
            checked.append(
                danger(line[i], x[i], top)[0] == (obs[i, AT["thread_danger"][0] + 16] > 0)
            )
        red, hp = obs[:, AT["red_skulls"][0]].copy(), obs[:, AT["hp_ratio"][0]].copy()
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            action = heads(policy, o, m)[0].argmax(1).cpu().numpy()
        obs, _, done, mask, results = sim.step_batch(action.astype(np.int64))
        hit = obs[:, AT["red_skulls"][0]] > red
        for e in results:  # 마지막 한 번은 관측으로 세지 못한다
            hit[e["env"]] = e["thread_hits"] > hits[e["env"]]
        hits += hit
        if len(past) == BACK:
            for i in np.flatnonzero(alive & hit):
                rows.append(
                    (hp[i], judge(*(np.array([p[k][i] for p in past]) for k in range(4)), top))
                )
        alive &= ~done
        steps += 1
    print(
        f"{args.model} {args.mult:g}배 {n}판, {len(rows)}번 맞음 (위험 계산이 관측과 같음 {np.mean(checked):.1%})"
    )
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01), (0, 1.01)):
        part = Counter(k for h, k in rows if lo <= h < hi)
        if part:
            shares = ", ".join(f"{k} {part[k] / part.total():.0%}" for k in KINDS)
            print(f"  HP {lo:.0%}~{min(hi, 1):.0%} ({part.total()}번): {shares}")


if __name__ == "__main__":
    main()
