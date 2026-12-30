"""학습된 정책망의 가중치를 시뮬레이터(Rust, 웹)가 읽는 파일 하나로 뽑는다.

여러 모델을 주면 행동 확률을 평균 내는 앙상블이 된다. 형식은 `sim_core/src/policy_mlp.rs`에 있다.
사용법: python -m tools.export_actor data4_a pen_skull_a --out sim/web/ai/basic.bin
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

MAGIC = b"MLP1"


def layers(policy) -> list[torch.nn.Linear]:
    """은닉층과 출력층. Rust 쪽은 Tanh만 계산하므로 다른 구조면 멈춘다."""
    if hasattr(policy, "gru"):
        raise ValueError("기억(--memory)이 있는 모델은 아직 뽑을 수 없다")
    if type(policy.features_extractor).__name__ != "FlattenExtractor":
        raise ValueError("관측을 바꾸는 층(--zoom)이 있는 모델은 뽑을 수 없다")
    net = list(policy.mlp_extractor.policy_net)
    linear, tanh = net[::2], net[1::2]
    if len(linear) != len(tanh) or not all(isinstance(t, torch.nn.Tanh) for t in tanh):
        raise ValueError("Tanh로 된 신경망만 뽑을 수 있다")
    return [*linear, policy.action_net]


def pack(policies: list, job: str, damage_mult: float) -> bytes:
    """머리말(JSON) 뒤에 층마다 가중치(출력 × 입력)와 편향을 16비트 실수로 적는다."""
    nets, body = [], []
    for policy in policies:
        ls = layers(policy)
        nets.append([ls[0].in_features, *(x.out_features for x in ls)])
        for x in ls:
            for t in (x.weight, x.bias):
                values = t.detach().cpu().numpy().astype("<f2")
                if not np.isfinite(values).all():
                    raise ValueError("16비트로 적을 수 없는 가중치가 있다")
                body.append(values.tobytes())
    head = json.dumps({"class": job, "damage_mult": damage_mult, "nets": nets}).encode()
    return MAGIC + struct.pack("<I", len(head)) + head + b"".join(body)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", help="runs/ 아래의 이름")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--job", default="basic")
    p.add_argument("--damage-mult", type=float, default=3.0, help="학습한 데미지 배율")
    args = p.parse_args()
    policies = [MaskablePPO.load(f"runs/{m}/best.zip", device="cpu").policy for m in args.models]
    data = pack(policies, args.job, args.damage_mult)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"{args.out}  {len(data) / 1e6:.2f}MB")


if __name__ == "__main__":
    main()
