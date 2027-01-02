"""대전의 예상 승률을 배운다. 자료는 maple-sim의 `examples/duel_win_data`가 만든다.

사용법: python -m duel.win train.bin --test test.bin held.bin --out duel_win.bin --hidden 32 32
"""

from __future__ import annotations

import argparse
import itertools
import json
import struct
from pathlib import Path

import maple_sim
import numpy as np
import torch
from torch import nn

MAGIC = b"DWN1"
OBS_VERSION = 1
FIGHT = 63
LEFT = 61  # `fight`에서 남은 시간의 자리
PIPS = 26  # 남은 막기
FOE = 29  # 상대의 모습이 시작하는 자리


def read(path: Path) -> dict[str, torch.Tensor]:
    rows = np.fromfile(path, "<f4").reshape(-1, 3 + 2 * FIGHT)
    seen = torch.from_numpy(rows[:, 3:].reshape(-1, 2, FIGHT).copy())
    h = seen[:, :, 0] - seen[:, :, FOE]
    time = seen[:, :, LEFT]
    extra = torch.stack([h, h * (1 - time), h / (0.1 + time) / 10], 2)
    return {
        "x": torch.cat([seen, extra], 2),
        "round": torch.from_numpy(rows[:, 0].astype(int)),
        "end": torch.from_numpy(rows[:, 1].astype(int)),
        "way": torch.from_numpy(rows[:, 2].astype(int)),
    }


class Net(nn.Module):
    """두 자리에서 따로 보고 합친다. 자리를 바꾸면 승과 패가 그대로 바뀐다."""

    def __init__(self, hidden: list[int]):
        super().__init__()
        sizes, layers = [FIGHT + 3, *hidden, 2], []
        for a, b in itertools.pairwise(sizes):
            layers += [nn.Linear(a, b), nn.Tanh()]
        self.net = nn.Sequential(*layers[:-1])
        self.sizes = sizes

    def forward(self, x):
        out = self.net(x)
        return torch.stack([out[:, 0, 0], out[:, 1, 0], out[:, 0, 1] + out[:, 1, 1]], 1)


def fit(data: dict, hidden: list[int], device: str, epochs: int) -> Net:
    torch.manual_seed(0)
    net = Net(hidden).to(device)
    x, end = data["x"].to(device), data["end"].to(device)
    steps = epochs * (len(x) // 4096)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        at = torch.randint(len(x), (4096,), device=device)
        loss = nn.functional.cross_entropy(net(x[at]), end[at])
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return net.cpu()


def measure(net: Net, data: dict) -> dict:
    """0번이 이길 확률(비기면 반)과 실제. 구간마다 라운드 수도 센다."""
    with torch.no_grad():
        p = net(data["x"]).softmax(1)
    guess = (p[:, 0] + p[:, 2] / 2).numpy()
    real = np.array([1, 0, 0.5])[data["end"].numpy()]
    left = data["x"][:, 0, LEFT].numpy() * 60
    rounds = data["round"].numpy()

    def row(pick):
        return {
            "rounds": len(np.unique(rounds[pick])),
            "guess": round(float(guess[pick].mean()), 4),
            "real": round(float(real[pick].mean()), 4),
        }

    bins = np.minimum((guess * 10).astype(int), 9)
    out = {
        "brier": round(float(((guess - real) ** 2).mean()), 5),
        "bins": {f"{k * 10}%": row(bins == k) for k in range(10) if (bins == k).any()},
    }
    # 앞선 쪽에서 본 오차. 자리마다 섞이면 서로 지워진다
    lead = guess > 0.5
    guess, real = np.where(lead, guess, 1 - guess), np.where(lead, real, 1 - real)
    times = {"5초 이하": left <= 5, "5~20초": (left > 5) & (left <= 20), "20초 이상": left > 20}
    out["times"] = {k: row(v) for k, v in times.items()}
    # 앞선 쪽의 막기
    pips = np.where(lead, data["x"][:, 0, PIPS].numpy(), data["x"][:, 1, PIPS].numpy())
    out["pips"] = {f"{k}번": row(np.round(pips * 3) == k) for k in range(4)}
    way = data["way"].numpy()
    # 10 아래는 정식 시작, 위는 아무 상황에서나 시작한 라운드
    out["ways"] = {int(k): row(way == k) for k in np.unique(way)}
    return out


def pack(net: Net) -> bytes:
    body = b"".join(
        t.detach().numpy().astype("<f2").tobytes()
        for m in net.net
        if isinstance(m, nn.Linear)
        for t in (m.weight, m.bias)
    )
    head = {"rules": maple_sim.duel_rules(), "obs": OBS_VERSION, "nets": [net.sizes]}
    text = json.dumps(head).encode()
    return MAGIC + struct.pack("<I", len(text)) + text + body


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("--test", type=Path, nargs="+", required=True)
    p.add_argument("--hidden", type=int, nargs="*", default=[])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    net = fit(read(a.train), a.hidden, a.device, a.epochs)
    for path in a.test:
        print(path.stem, json.dumps(measure(net, read(path)), ensure_ascii=False, indent=1))
    if a.out:
        a.out.write_bytes(pack(net))


if __name__ == "__main__":
    main()
