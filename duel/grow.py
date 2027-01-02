"""`duel.league`를 더 나아지지 않을 때까지 되풀이한다.

한 번에 두 차례(1억 스텝)를 더 배우고, 배우기 전의 자신과 싸운다. 이긴 라운드가 `--gain`보다 적은 일이
잇달아 두 번 나오면 학습률을 다음 값으로 내리고, 마지막 학습률에서도 그러면 멈춘다.
사용법: python -m duel.grow <이름>. 사냥꾼은 <이름>_hunt*에서 찾고, 기록은 runs/duel/<이름>/grow.jsonl에 적는다.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from maple_sim import duel_eval

from duel.export import load, read
from duel.train import RUNS


def rate(a: Path, b: Path | str, late: int = 11, rounds: int = 8192) -> float:
    """웹의 매우 어려움과 같은 늦음(11~15틱)으로 싸운다. 봇은 20틱이다."""
    foe = read(b) if isinstance(b, Path) else b
    late_b = 11 if isinstance(b, Path) else 20
    return duel_eval(read(a), foe, rounds, late, late_b, 3_000_000_000, threads=8, spread=4)["rate"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--hunters", type=Path, nargs="*", default=[], help="이름이 다른 사냥꾼")
    p.add_argument("--lrs", type=float, nargs="+", default=[1.5e-4, 5e-5])
    p.add_argument("--gain", type=float, default=0.53)
    p.add_argument("--most", type=float, default=3e9, help="넘기지 않을 스텝")
    a = p.parse_args()
    home = RUNS / a.name
    last, first = home / "last.pt", None
    for lr in a.lrs:
        flat = 0
        while flat < 2 and load(last)["steps"] < a.most:
            steps = load(last)["steps"]
            before = RUNS / f"{a.name}_{steps // 1_000_000}m.pt"
            if not before.exists():
                shutil.copy2(last, before)
            first = first or before
            hunters = [*a.hunters, *sorted(RUNS.glob(f"{a.name}_hunt*/last.pt"))]
            args = [a.name, "--hunters", *hunters, "--turns", 2, "--lr", lr]
            subprocess.run([sys.executable, "-m", "duel.league", *map(str, args)], check=True)
            row = {
                "steps": load(last)["steps"],
                "lr": lr,
                "before": rate(last, before),
                "first": rate(last, first),
                "Mix": rate(last, "Mix"),
                "hard_Mix": rate(last, "Mix", 16),
            }
            flat = flat + 1 if row["before"] < a.gain else 0
            with (home / "grow.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            print("자람", row, flush=True)


if __name__ == "__main__":
    main()
