"""two_skulls.py <모델> <판수> <해골 | altar> <규칙>...  해골이 적은 채로 시작한 전투의 승률.

해골 수 뒤에 r을 붙이면(2r) 실의 배치를 무작위로 한다. altar를 적으면 해골 수 대신 제단이 곧 생기는 제단 연습 상태에서 시작한다. 가서 누르는 솜씨만 볼 때 쓴다.

규칙은 none 또는 `hit_hp=0.3,go_hp=0.5`처럼 `AltarRule`의 값을 적는다. 정책 위에 그 규칙을 얹는다.
"""

import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from methods.altar_rule import AltarRule
from tools.grow import heads

SEED = 3_200_000_000
FALLEN = {n: i for n, i, _ in maple_sim.obs_layout()}["respawn"]


def fights(policy, rule, n: int, start: dict, seed: int = SEED, mult: float = 1.5) -> list[dict]:
    size = policy.observation_space.shape[0]
    sim = maple_sim.VecSim(n, seed=seed, damage_mult=mult, threads=3, **start)
    obs, mask = sim.reset_batch(seed)
    ended: dict[int, dict] = {}
    while len(ended) < n:
        o, m = (
            torch.as_tensor(obs, device=policy.device),
            torch.as_tensor(mask, device=policy.device),
        )
        with torch.no_grad():
            action = heads(policy, o[:, :size], m)[0].argmax(1)
            if rule:
                action = rule(o, m, action)[0]
        obs, _, _, mask, done = sim.step_batch(action.cpu().numpy().astype(np.int64))
        for e in done:
            ended.setdefault(e["env"], e)
    return [ended[i] for i in range(n)]


def line(rows: list[dict]) -> str:
    mean = {
        k: np.mean([r[k] for r in rows]) for k in ("thread_hits", "purifies", "deaths", "seconds")
    }
    clear = np.mean([r["outcome"] == "clear" for r in rows])
    altar = np.mean([r["purifies"] > 0 for r in rows])
    # HP로 졌으면 쓰러진 상태로 끝난다
    tied = np.mean([r["outcome"] == "deca_out" and r["obs"][FALLEN] <= 0 for r in rows])
    red = [r["thread_hits"] for r in rows]
    done = np.sum([r["purifies"] for r in rows]) / max(np.sum(red), 1)
    left = np.mean([r["boss_hp"] for r in rows])
    return (
        f"승률 {clear:5.1%} 깎은 HP {1 - left:4.0%} | 제단 {mean['purifies']:.2f}번, 쓴 판 {altar:4.0%} | 맞은 뒤 해제 {done:3.0%} | "
        f"실 {mean['thread_hits']:.2f} 실로 짐 {tied:4.0%} 사망 {mean['deaths']:.2f} | {mean['seconds']:.0f}초"
    )


def main() -> None:
    torch.set_num_threads(1)
    name, n, skulls = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    shape = {"random_threads": 1.0} if skulls in ("2r", "3r", "4r", "5r") else {}
    start = (
        {"altar_start": (1.0, 0)}
        if skulls == "altar"
        else {"skulls": (1.0, int(skulls.rstrip("r"))), **shape}
    )
    policy = MaskablePPO.load(f"runs/{name}/best.zip", device="cuda").policy
    for text in sys.argv[4:]:
        pairs = [p.split("=") for p in text.split(",")] if text != "none" else []
        values = {
            k: v == "True" if k in ("rush", "free_hit", "dodge") else float(v) for k, v in pairs
        }
        rule = AltarRule(**values) if pairs else None
        print(f"{name} {skulls:>5s} {text:34s} {line(fights(policy, rule, n, start))}", flush=True)


if __name__ == "__main__":
    main()
