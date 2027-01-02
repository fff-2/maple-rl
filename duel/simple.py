"""사람이 쓸 만한 단순한 방법으로 AI를 얼마나 이길 수 있는지 찾는다.

방법 하나는 표 하나다: 거리 4칸 × 상대가 하는 것 6가지마다 할 행동, 일어날 때 할 것, 1타가 닿은 뒤 할 것.
무작위 표에서 시작해 잘 이기는 표를 조금씩 바꿔 가며 찾고, 가장 나은 것들을 새 판으로 다시 잰다.
찾는 판 수가 같아야 모델끼리 견줄 수 있다.

사용법: python -m duel.simple runs/duel/main/last.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from duel.evaluate import LATE
from duel.export import load
from duel.tables import CHAIN, FOE, GENES, WAKE, children, moves
from duel.train import ACTIONS, Net, matches_over, pick, player


def rates(net: Net, genes: np.ndarray, steps: int, seed: int, device) -> tuple[np.ndarray, ...]:
    """표마다 AI를 이긴 비율과 판 수"""
    from maple_sim import DuelVecSim

    n = len(genes)
    sim = DuelVecSim(n, seed=seed, bots=0, late=(LATE, LATE), varied=0.0, threads=4)
    obs, _ = sim.reset_batch()
    won, played = np.zeros(n), np.zeros(n)
    actions = np.zeros(2 * n, np.int64)
    h, fresh = None, torch.ones(n, dtype=torch.bool, device=device)
    with torch.inference_mode():
        for _ in range(steps):
            seen = torch.from_numpy(obs[::2]).to(device)
            logits, h = net.step(seen, h, fresh)
            actions[::2] = pick(logits.log_softmax(-1)).cpu().numpy()
            actions[1::2] = moves(genes, obs[1::2])
            obs, _, _, _, episodes = sim.step_batch(actions)
            if net.gru:
                fresh = torch.zeros_like(fresh)
                fresh[matches_over(episodes)] = True
            for e in episodes:
                played[e["env"]] += 1
                won[e["env"]] += {0: 0.0, 1: 1.0}.get(e["winner"], 0.5)
    return won / np.maximum(played, 1), played


def search(net: Net, device, turns: int, n: int, steps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    genes = rng.integers(12, size=(n, GENES))
    trend = []
    for turn in range(turns):
        rate, _ = rates(net, genes, steps, 7_000_000_000 + seed * 100_000 + turn * 2_000, device)
        order = np.argsort(-rate)
        best = genes[order[: n // 10]]
        trend.append(float(rate[order[: n // 10]].mean()))
        genes = np.concatenate([best, children(best, n - len(best), rng)])
    # 여러 번 고르면 운이 좋은 표가 뽑히므로 새 판으로 다시 잰다
    top = np.repeat(best[:16], n // 16, axis=0)
    rate, played = rates(net, top, steps, 8_000_000_000 + seed * 100_000, device)
    won = (rate * played).reshape(16, -1).sum(1)
    total = played.reshape(16, -1).sum(1)
    i = int(np.argmax(won / total))
    return {
        "rate": float(won[i] / total[i]),
        "rounds": int(total[i]),
        "genes": best[i],
        "trend": trend,
        "best": best[:16],
    }


def show(genes: np.ndarray) -> str:
    lines = ["| 거리 | " + " | ".join(FOE) + " |", "|---" * (len(FOE) + 1) + "|"]
    for d, name in enumerate(["160 안", "250 안", "450 안", "더 멀리"]):
        row = genes[d * len(FOE) : (d + 1) * len(FOE)]
        lines.append(f"| {name} | " + " | ".join(ACTIONS[g] for g in row) + " |")
    after = ["늘 2타", "하지 않음", "맞은 것을 보고 2타"][genes[CHAIN] % 3]
    return "\n".join([*lines, "", f"일어날 때 {ACTIONS[genes[WAKE]]}, 1타가 닿은 뒤 {after}"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--tables", type=int, default=512)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    for path in a.models:
        net = player(load(path)["net"], a.device)
        found = search(net, a.device, a.turns, a.tables, a.steps, a.seed)
        print(f"\n{path}: 가장 나은 단순한 방법 {found['rate']:.1%} ({found['rounds']}판)")
        print("세대마다 위 10%의 평균: " + " ".join(f"{t:.0%}" for t in found["trend"]))
        print(show(found["genes"]), flush=True)


if __name__ == "__main__":
    main()
