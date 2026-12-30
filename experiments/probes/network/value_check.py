"""가치망이 장면을 종류별로 제대로 매기는가. 가치에서 그 뒤 실제로 받은 할인 보상 합계를 뺀 값(점)을 적는다.

value_check.py runs/<이름>/last.zip --n 512

확률대로 고르는 정책으로 싸운다(가치망이 배우는 정책). `--best`면 가장 확률이 큰 행동만 고른다.
"""

import argparse
import json
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
GAMMA = 0.9995


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--best", action="store_true")
    p.add_argument("--seed", type=int, default=3_590_000_000)
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    unit = json.loads(Path(args.model).with_name("scale.json").read_text())["var"] ** 0.5
    n = args.n
    sim = maple_sim.VecSim(
        n, seed=args.seed, damage_mult=1.5, skulls=(1.0, 2), random_threads=1.0, random_start=1.0,
        threads=3, mist_damage=0.2, downed_damage=0.2, gamma=GAMMA, skull_lost=-16.0,
    )  # fmt: skip
    obs, mask = sim.reset_batch(args.seed)
    size = policy.observation_space.shape[0]
    keep = [AT[k] for k in ("hp_ratio", "red_skulls", "green_skulls", "altar_active")]
    values, rewards, seen, lives, won = [], [], [], [], np.zeros(n)
    live = np.ones(n, bool)
    while live.any():
        with torch.no_grad():
            o, m = (
                torch.as_tensor(obs[:, :size], device="cuda"),
                torch.as_tensor(mask, device="cuda"),
            )
            logits = heads(policy, o, m)[0]
            pick = logits.argmax(1) if args.best else torch.multinomial(logits.softmax(-1), 1)[:, 0]
            values.append(policy.predict_values(o)[:, 0].cpu().numpy() * unit)
            pick = pick.cpu().numpy()
        seen.append(obs[:, keep].copy())
        lives.append(live.copy())
        obs, reward, _, mask, results = sim.step_batch(pick.astype(np.int64))
        rewards.append(reward * live)
        for e in results:
            if live[e["env"]]:
                live[e["env"]] = False
                won[e["env"]] = e["outcome"] == "clear"
    values, rewards, seen, lives = map(np.array, (values, rewards, seen, lives))
    back = np.zeros_like(rewards, dtype=float)
    after = np.zeros(n)
    for t in range(len(rewards) - 1, -1, -1):
        after = rewards[t] + GAMMA * after
        back[t] = after
    hp, red, green, altar = np.moveaxis(seen, 2, 0)
    gap = np.where(lives, values - back, np.nan)
    print(f"승률 {won.mean():.1%}, 가치 - 실제 전체 평균 {np.nanmean(gap):+.1f}점")

    def show(name, at):
        at = at & lives
        each = np.array([gap[at[:, i], i].mean() for i in range(n) if at[:, i].any()])  # 전투마다
        if len(each) < 20:
            return
        win = np.array([won[i] for i in range(n) if at[:, i].any()])
        print(
            f"{name}: 장면 {at.sum() / lives.sum():.1%} 가치 {values[at].mean():+.1f} 실제 {back[at].mean():+.1f}"
            f" 차이 {gap[at].mean():+.1f} (전투 평균 {each.mean():+.1f}±{1.96 * each.std() / len(each) ** 0.5:.1f},"
            f" {len(each)}판, 이긴 비율 {win.mean():.0%})"
        )

    two = green * 5 > 1.5
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
        at = (hp >= lo) & (hp < hi)
        show(f"HP {lo:.0%}~{min(hi, 1):.0%} 초록 둘", at & two & (red == 0))
        show(f"HP {lo:.0%}~{min(hi, 1):.0%} 빨강, 제단 없음", at & (red > 0) & (altar == 0))
        show(f"HP {lo:.0%}~{min(hi, 1):.0%} 빨강, 제단 있음", at & (red > 0) & (altar > 0))
        show(f"HP {lo:.0%}~{min(hi, 1):.0%} 하나 남음", at & ~two & (red == 0))
    hit = np.zeros_like(lives)
    hit[1:] = lives[1:] & (red[1:] > red[:-1])
    b = np.zeros_like(hit)
    b[:-1] = hit[1:]
    t, i = np.nonzero(b)
    jump = rewards[t, i] + GAMMA * values[t + 1, i] - values[t, i]
    for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
        at = (hp[t, i] >= lo) & (hp[t, i] < hi) & (red[t, i] == 0) & two[t, i]
        if at.sum() > 20:
            x = jump[at]
            print(
                f"맞는 순간 HP {lo:.0%}~{min(hi, 1):.0%}: {at.sum()}번, 보상 + 가치 변화 {x.mean():+.2f}±{1.96 * x.std() / len(x) ** 0.5:.2f}점,"
                f" 보상 {rewards[t, i][at].mean():+.2f}, 가치-실제 맞기 전 {gap[t, i][at].mean():+.1f} 뒤 {gap[t + 1, i][at].mean():+.1f}"
            )


if __name__ == "__main__":
    main()
