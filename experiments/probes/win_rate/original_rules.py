"""목표 난도로 배운 모델이 원래 규칙(웹)에서는 얼마나 이기는가. 규칙을 하나씩 어렵게 바꿔 본다.

original_rules.py 모델.zip --n 1024 --bin 정책파일   (정책 파일은 policy_eval로 웹 모델과 견줄 때 쓴다)
"""

import argparse
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.export_actor import pack
from tools.grow import heads

HARD = {"mist_damage": 0.2, "downed_damage": 0.2}
ANY = {"random_threads": 1.0, "random_start": 1.0}
CASES = {
    "원래 규칙 (해골 5개)": {},
    "해골 2개": {"skulls": (1.0, 2)},
    "해골 5개, 실과 자리 무작위": ANY,
    "해골 5개, 독과 잔영 20%": HARD,
    "목표 난도 (모두)": {"skulls": (1.0, 2), **ANY, **HARD},
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--seed", type=int, default=3_660_000_000)
    p.add_argument("--bin", type=Path)
    p.add_argument(
        "--by-skulls", action="store_true", help="목표 난도에서 해골 2, 3, 4, 5개로 시작"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    if args.bin:
        args.bin.write_bytes(pack([policy], "basic", 1.5))
        policy.to("cuda")
    size = policy.observation_space.shape[0]
    cases = CASES
    if args.by_skulls:
        cases = {
            f"목표 난도, 해골 {k}개": {"skulls": (1.0, k), **ANY, **HARD} for k in (2, 3, 4, 5)
        }
    for name, rules in cases.items():
        sim = maple_sim.VecSim(args.n, seed=args.seed, threads=3, damage_mult=1.5, **rules)
        obs, mask = sim.reset_batch(args.seed)
        ends = {}
        while len(ends) < args.n:
            with torch.no_grad():
                o = torch.as_tensor(obs[:, :size], device="cuda")
                act = heads(policy, o, torch.as_tensor(mask, device="cuda"))[0].argmax(1)
            obs, _, _, mask, done = sim.step_batch(act.cpu().numpy().astype(np.int64))
            for e in done:
                ends.setdefault(e["env"], e)
        won = np.mean([e["outcome"] == "clear" for e in ends.values()])
        err = 1.96 * (won * (1 - won) / args.n) ** 0.5
        altar = np.mean([e["purifies"] for e in ends.values()])
        hits = np.mean([e["thread_hits"] for e in ends.values()])
        late = np.mean([e["outcome"] == "timeout" for e in ends.values()])
        print(
            f"{name}: {won:.1%}±{err:.1%}, 제단 {altar:.1f}번, 실 {hits:.1f}번, 시간 초과 {late:.0%}",
            flush=True,
        )


if __name__ == "__main__":
    main()
