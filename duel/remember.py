"""기억이 없는 모델의 옆에 GRU를 붙인다. 처음에는 원래 모델과 똑같이 움직이고, 기억은 이어 배우며 익힌다.

출력은 앞단의 값과 기억을 나란히 읽고, 기억에서 오는 가중치는 0에서 시작한다.
사용법: python -m duel.remember runs/duel/league/last.pt runs/duel/gru_start.pt --memory 128
        python -m duel.train <이름> --init runs/duel/gru_start.pt --gru 128 --skip
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from duel.export import load
from duel.memory import MARK
from duel.train import Net


@torch.no_grad()
def remember(net: dict[str, torch.Tensor], memory: int) -> dict[str, torch.Tensor]:
    if MARK in net:
        raise ValueError("이미 기억이 있는 모델이다")
    hidden = [net[f"pi.{i}.weight"].shape[0] for i in (0, 2)]
    new = Net(hidden, memory, skip=True)
    for name in ("pi", "v"):
        part, head = getattr(new, name), getattr(new, name).head[0]
        for i in (0, 2):
            part.front[i].weight.copy_(net[f"{name}.{i}.weight"])
            part.front[i].bias.copy_(net[f"{name}.{i}.bias"])
        head.weight.zero_()
        head.weight[:, : hidden[-1]] = net[f"{name}.4.weight"]
        head.bias.copy_(net[f"{name}.4.bias"])
    return new.state_dict()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--memory", type=int, default=128)
    a = p.parse_args()
    old = load(a.model)
    torch.manual_seed(0)
    kept = {k: old[k] for k in ("rules", "late", "steps")}
    torch.save({"net": remember(old["net"], a.memory), **kept}, a.out)


if __name__ == "__main__":
    main()
