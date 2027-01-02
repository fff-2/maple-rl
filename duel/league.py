"""약점 메우기: 본체를 더 가르치고, 그 본체만 노리는 사냥꾼을 새로 만들어 상대로 넣기를 되풀이한다.

사용법: python -m duel.league <이름> --hunters runs/duel/hunt_new/last.pt --turns 8
이름의 학습이 이미 있어야 한다. 사냥꾼이 이긴 비율은 runs/duel/<이름>/league.jsonl에 적는다.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from duel import evaluate, simple
from duel.export import load
from duel.tables import GENES
from duel.train import RUNS


def train(*args: object) -> None:
    subprocess.run([sys.executable, "-m", "duel.train", *map(str, args)], check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--hunters", type=Path, nargs="*", default=[], help="이미 있는 사냥꾼")
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--steps", type=float, default=5e7, help="한 번에 본체가 더 배울 스텝")
    p.add_argument("--searches", type=int, default=2, help="단순한 방법을 찾는 횟수")
    p.add_argument("--hunt-steps", type=float, default=2.5e7)
    p.add_argument("--entropy", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--late", type=int, nargs=2, default=[11, 20], help="늦게 보는 틱의 범위")
    p.add_argument("--share", type=float, nargs=4, default=[0.35, 0.3, 0.15, 0.2])
    a = p.parse_args()
    home = RUNS / a.name
    last, hunters = home / "last.pt", list(a.hunters)
    play = evaluate.player(2048)
    tables = home / "tables.npy"
    known = np.load(tables) if tables.exists() else np.zeros((0, GENES), int)
    seed = 100 + len(known)
    shape = json.loads((home / "config.json").read_text())["args"]
    shape = ["--gru", shape.get("gru", 0), "--hidden", *shape["hidden"]]
    for _ in range(a.turns):
        # 사냥꾼을 만나는 자리를 넓힌다. 학습률과 엔트로피는 내려간 값에 머문다
        train(a.name, "--resume", "--guests", *hunters, "--share", *a.share,
              "--entropy", a.entropy, a.entropy, "--lr", a.lr, a.lr, "--late", *a.late,
              "--steps", load(last)["steps"] + a.steps)  # fmt: skip
        me = simple.player(load(last)["net"], "cuda")
        weak = []
        for _ in range(a.searches):
            found = simple.search(me, "cuda", 7, 512, 3000, seed)
            seed += 1
            weak.append(round(found["rate"], 3))
            known = np.concatenate([known, found["best"]])
        np.save(tables, known)
        n = len(hunters)
        name = f"{a.name}_hunt{n:02d}"
        # 처음부터 배우는 사냥꾼과 본체에서 시작하는 사냥꾼을 번갈아 만든다
        start = ["--init", last] if n % 2 else []
        train(name, "--hunt", last, *start, *shape, "--steps", a.hunt_steps, "--seed", n,
              "--eval-every", 0)  # fmt: skip
        hunters.append(RUNS / name / "last.pt")
        me = evaluate.model(last)
        row = {
            "steps": load(last)["steps"],
            "simple": weak,
            "start": "본체" if start else "처음",
            "hunters": {
                h.parent.name: evaluate.score(play(evaluate.model(h), me)) for h in hunters
            },
            "Mix": evaluate.score(play(me, "Mix", 20)),
            "Jump": evaluate.score(play(me, "Jump", 18)),
        }
        with (home / "league.jsonl").open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
