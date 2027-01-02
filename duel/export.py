"""대전 정책망의 가중치를 시뮬레이터(Rust, 웹)가 읽는 파일로 뽑는다.

형식: `"DUE1"`, 머리말 길이(u32), 머리말(JSON), 층마다 가중치(출력 × 입력)와 편향(f16).
여러 모델을 주면 행동 확률을 평균 낸다. 읽는 쪽은 `sim_core/src/duel_ai.rs`에 있다.
사용법: python -m duel.export runs/duel/main/last.pt --out duel.bin
"""

from __future__ import annotations

import argparse
import itertools
import json
import struct
from pathlib import Path

import numpy as np
import torch

from duel.memory import MARK

MAGIC = b"DUE1"
# 관측의 뜻이 바뀌면 올린다
OBS_VERSION = 1
DUEL_OBS = 175
DUEL_ACTS = 12


def layers(net: dict, head: str = "pi.") -> list[tuple[torch.Tensor, torch.Tensor]]:
    """정책망의 층을 순서대로. 은닉층 사이는 늘 Tanh다."""
    names = [k[len(head) :] for k in net if k.startswith(head) and k.endswith(".weight")]
    at = sorted(int(n.split(".")[0]) for n in names)
    return [(net[f"{head}{i}.weight"], net[f"{head}{i}.bias"]) for i in at]


def pack(models: list[dict]) -> bytes:
    """`models`는 train.py가 저장한 것. 늦음과 규칙이 다른 모델은 섞지 않는다."""
    rules, late = models[0]["rules"], models[0]["late"]
    if any((m["rules"], m["late"]) != (rules, late) for m in models):
        raise ValueError("규칙이나 늦음이 다른 모델은 함께 뽑을 수 없다")
    if any(MARK in m["net"] for m in models):
        raise ValueError("GRU 모델은 아직 뽑을 수 없다")
    nets, body = [], []
    for model in models:
        ls = layers(model["net"])
        sizes = [ls[0][0].shape[1], *(w.shape[0] for w, _ in ls)]
        if (sizes[0], sizes[-1]) != (DUEL_OBS, DUEL_ACTS):
            raise ValueError(f"입력 {DUEL_OBS}, 출력 {DUEL_ACTS}이 아니다: {sizes}")
        nets.append(sizes)
        for layer in ls:
            for t in layer:
                with np.errstate(over="ignore"):
                    values = t.detach().cpu().numpy().astype("<f2")
                if not np.isfinite(values).all():
                    raise ValueError("16비트로 적을 수 없는 가중치가 있다")
                body.append(values.tobytes())
    return frame({"rules": rules, "obs": OBS_VERSION, "late": late, "nets": nets}, b"".join(body))


def frame(head: dict, body: bytes) -> bytes:
    text = json.dumps(head).encode()
    return MAGIC + struct.pack("<I", len(text)) + text + body


def rules_of(data: bytes) -> int:
    """뽑은 파일이 배운 규칙. 늘 한 가지만 하는 정책은 0이다."""
    size = struct.unpack("<I", data[4:8])[0]
    return json.loads(data[8 : 8 + size])["rules"]


def constant(action: int) -> bytes:
    """늘 한 가지만 하는 정책. 가만히 있는 상대로 쓴다."""
    bias = np.zeros(DUEL_ACTS, "<f2")
    bias[action] = 100
    head = {"rules": 0, "obs": OBS_VERSION, "late": 15, "nets": [[DUEL_OBS, DUEL_ACTS]]}
    return frame(head, bytes(2 * DUEL_OBS * DUEL_ACTS) + bias.tobytes())


def unpack(data: bytes) -> dict:
    """뽑은 파일을 학습 쪽 모델로 되돌린다."""
    size = struct.unpack("<I", data[4:8])[0]
    head = json.loads(data[8 : 8 + size])
    if len(head["nets"]) != 1:
        raise ValueError("신경망이 여럿인 파일은 읽을 수 없다")
    values = torch.from_numpy(np.frombuffer(data[8 + size :], "<f2").astype(np.float32))
    net, at = {}, 0
    for i, (a, b) in enumerate(itertools.pairwise(head["nets"][0])):
        net[f"pi.{2 * i}.weight"] = values[at : at + a * b].view(b, a)
        net[f"pi.{2 * i}.bias"] = values[at + a * b : at + (a + 1) * b]
        at += (a + 1) * b
    return {"net": net, "rules": head["rules"], "late": head["late"]}


def load(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def read(path: str | Path) -> bytes:
    """뽑아 둔 파일은 그대로, 학습 중에 저장한 모델은 뽑아서 돌려준다."""
    path = Path(path)
    return pack([load(path)]) if path.suffix == ".pt" else path.read_bytes()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", type=Path, help="train.py가 저장한 .pt")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = pack([load(m) for m in args.models])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"{args.out}  {len(data) / 1000:.0f}KB")


if __name__ == "__main__":
    main()
