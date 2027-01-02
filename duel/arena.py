"""torch로 하는 평가. Rust의 duel_eval이 읽지 못하는 GRU 모델을 재고, 라운드마다의 승률을 견준다.

duel_eval처럼 정식 시작에서 경기마다 처음 두 라운드를 센다. 봇은 늘 오른쪽이다.
2라운드에서 더 이기면 경기 중에 상대에게 맞춰 가는 것이다.
사용법: python -m duel.arena runs/duel/gru/last.pt runs/duel/mlp/last.pt
        --foes Mix:20 Jump:18 runs/duel/hunt/last.pt tables.npy
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from duel import evaluate
from duel.export import unpack
from duel.tables import moves
from duel.train import matches_over, pick, player

# 비기면 둘 다 1승이므로 세 라운드를 넘지 않는다
ROUNDS = 3


class Hand:
    """한쪽을 맡는 모델이나 표들"""

    def __init__(self, who: bytes | dict | np.ndarray, rows: np.ndarray, device) -> None:
        self.rows, self.device = rows, device
        self.genes = self.net = self.h = None
        if isinstance(who, np.ndarray):
            self.genes = who[np.arange(len(rows)) % len(who)]
        else:
            self.net = player((unpack(who) if isinstance(who, bytes) else who)["net"], device)

    def act(self, obs: np.ndarray, fresh: np.ndarray) -> np.ndarray:
        if self.net is None:
            return moves(self.genes, obs[self.rows])
        seen = torch.from_numpy(obs[self.rows]).to(self.device)
        forget = torch.from_numpy(fresh).to(self.device)
        logits, self.h = self.net.step(seen, self.h, forget)
        return pick(logits).cpu().numpy()


@torch.inference_mode()
def play(a, b, rounds: int, late_b: int = evaluate.LATE, seed: int = evaluate.EVAL_SEED,
         threads: int = 4, device=None) -> dict:  # fmt: skip
    """a가 본 결과. duel_eval의 칸에 라운드마다의 점수(`by_round`)를 더했다."""
    from maple_sim import DuelVecSim

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n = math.ceil(rounds / 2)
    ids, bot = np.arange(n), isinstance(b, str)
    if not bot and late_b != evaluate.LATE:
        raise ValueError("늦음은 봇만 바꿀 수 있다")
    late = (evaluate.LATE, evaluate.LATE)
    sim = DuelVecSim(n, seed, n if bot else 0, late=late, varied=0.0, threads=threads)
    if bot:
        sim.set_foes([(b, late_b, late_b, 1.0)])
    obs, _ = sim.reset_batch()
    seat = ids * 0 if bot else ids % 2
    hands = [Hand(a, 2 * ids + seat, device)]
    if not bot:
        hands.append(Hand(b, 2 * ids + 1 - seat, device))
    won = np.full((n, ROUNDS), np.nan)
    at, over, timeouts = np.zeros(n, int), np.zeros(n, bool), 0
    actions, fresh = np.zeros(2 * n, np.int64), np.ones(n, bool)
    with torch.random.fork_rng(["cuda"] if str(device).startswith("cuda") else []):
        torch.manual_seed(seed)
        # 먼저 끝난 것만 세면 짧은 라운드에 치우치므로 모든 경기의 끝까지 한다
        while not over.all():
            for hand in hands:
                actions[hand.rows] = hand.act(obs, fresh)
            obs, _, _, _, episodes = sim.step_batch(actions)
            for e in episodes:
                i = e["env"]
                if not over[i]:
                    won[i, at[i]] = 0.5 if e["winner"] > 1 else float(e["winner"] == seat[i])
                    timeouts += e["timeout"] and at[i] < 2
                    at[i] += 1
            fresh[:] = False
            fresh[matches_over(episodes)] = True
            over |= fresh
    first = won[:, :2]
    seats = [first[seat == s] for s in (0, 1)]
    gap = first[:, 1] - first[:, 0]
    return {
        "rounds": first.size,
        "wins": int((first == 1).sum()),
        "draws": int((first == 0.5).sum()),
        "losses": int((first == 0).sum()),
        "timeouts": int(timeouts),
        "rate": float(first.mean()),
        "seat_rates": tuple(float(s.mean()) if s.size else None for s in seats),
        # 3라운드는 1대1일 때만 있어 앞의 둘과 바로 견줄 수 없다
        "by_round": [float(np.nanmean(r)) if (~np.isnan(r)).any() else None for r in won.T],
        "gap": float(gap.mean()),
        "gap_error": float(1.96 * gap.std() / math.sqrt(n)),
    }


def foe(text: str) -> tuple[str, object, int]:
    """`Mix:20`(봇과 늦음), 모델, 표들(.npy)"""
    path = Path(text)
    if path.suffix == ".npy":
        return path.stem, np.load(path), evaluate.LATE
    if path.suffix:
        return evaluate.label(path), evaluate.model(path), evaluate.LATE
    name, _, late = text.partition(":")
    return text, name, int(late or 18)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--foes", nargs="+", default=["Mix:20", "Jump", "Turtle", "Counter"])
    p.add_argument("--rounds", type=int, default=2048)
    p.add_argument("--seed", type=int, default=evaluate.EVAL_SEED)
    p.add_argument("--device")
    a = p.parse_args()
    foes = [foe(f) for f in a.foes]
    print("| 모델 | 상대 | 승률 | 1라운드 | 2라운드 | 3라운드 | 2라운드 - 1라운드 |")
    print("|---|---|---|---|---|---|---|")
    for path in a.models:
        me = evaluate.model(path)
        for name, who, late in foes:
            r = play(me, who, a.rounds, late, a.seed, device=a.device)
            each = " | ".join("-" if x is None else f"{x:.1%}" for x in r["by_round"])
            gap = f"{100 * r['gap']:+.1f} ±{100 * r['gap_error']:.1f}%p"
            print(
                f"| {evaluate.label(path)} | {name} | {r['rate']:.1%} | {each} | {gap} |",
                flush=True,
            )


if __name__ == "__main__":
    main()
