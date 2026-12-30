"""hit_causes.py <모델> <전투 수> <무작위 실 비율> <규칙|none>  실에 맞기 직전의 상태를 나눠 센다.

맞기 직전 스텝과 0.5초 전(8스텝)에 무엇을 하고 있었는지 본다. 규칙으로도 못 피하는 까닭을 찾을 때 쓴다.
"""

import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from methods.altar_rule import CELLS, MID, AltarRule
from tools.grow import heads

SEED = 3_300_000_000
AT = {n: i for n, i, _ in maple_sim.obs_layout()}
BACK = 20


def main() -> None:
    torch.set_num_threads(1)
    name, n, share, text = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    policy = MaskablePPO.load(f"runs/{name}/best.zip", device="cuda").policy
    size = policy.observation_space.shape[0]
    values = dict(p.split("=") for p in text.split(",")) if text != "none" else {}
    rule = AltarRule(**{k: float(v) for k, v in values.items()}) if values else None
    sim = maple_sim.VecSim(n, seed=SEED, damage_mult=1.5, random_threads=share, threads=3)
    obs, mask = sim.reset_batch(SEED)
    alive, rows = np.ones(n, bool), []
    past = np.zeros(
        (BACK, n, 5), np.float32
    )  # 움직일 수 있나, 공중, 발밑 위험, 가까운 안전한 칸, 행동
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
        action = action.cpu().numpy().astype(np.int64)
        cells = obs[:, AT["thread_danger"] : AT["thread_danger"] + CELLS]
        away = np.where(cells == 0, np.abs(np.arange(CELLS) - MID), 99).min(1)
        past = np.roll(past, -1, 0)
        past[-1] = np.stack(
            [mask[:, 1] | mask[:, 2], obs[:, AT["is_grounded"]] < 0.5, cells[:, MID], away, action],
            1,
        )
        obs, _, done, mask, _ = sim.step_batch(action)
        alive &= ~done
        red = np.rint(obs[:, AT["red_skulls"]] * 5)
        for i in np.flatnonzero(alive & (red > before)):
            rows.append(past[:, i].copy())
        before = red
    r = np.array(rows)  # (맞은 횟수, 시간, 값)
    half = r[:, -8]
    seen = r[:, -8:, 2] > 0
    parts = {
        "맞기 직전에 움직일 수 없었다": r[:, -1, 0] == 0,
        "0.5초 내내 움직일 수 없었다": (r[:, -8:, 0] == 0).all(1),
        "맞기 직전에 공중이었다": r[:, -1, 1] > 0,
        "0.5초 전 발밑에 경고가 없었다": half[:, 2] <= 0,
        "0.5초 전 안전한 자리가 3칸(84px) 밖": half[:, 3] > 3,
        "0.5초 안에 공격을 시작했다": ((r[:, -8:, 4] == 5) & (r[:, -8:, 0] > 0)).any(1),
        "  그중 이미 경고가 있을 때": ((r[:, -8:, 4] == 5) & (r[:, -8:, 0] > 0) & seen).any(1),
    }
    print(f"{name} 무작위 {share:.0%} {text}: {n}판에서 {len(r)}번 맞음")
    for k, v in parts.items():
        print(f"  {k}: {v.mean():.0%}")


if __name__ == "__main__":
    main()
