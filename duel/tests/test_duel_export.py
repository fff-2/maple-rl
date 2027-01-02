import itertools
import json
import struct

import numpy as np
import pytest
import torch

from duel.export import constant, pack, read
from duel.train import DUEL_OBS, Net


def model(hidden=(256, 256), rules=7, late=16) -> dict:
    return {"net": Net(list(hidden)).state_dict(), "rules": rules, "late": late}


def probs(data: bytes, obs: np.ndarray) -> np.ndarray:
    """Rust가 읽는 순서대로 읽어 계산한다."""
    size = struct.unpack("<I", data[4:8])[0]
    head = json.loads(data[8 : 8 + size])
    values = np.frombuffer(data[8 + size :], "<f2").astype(np.float32)
    at, out = 0, 0.0
    for sizes in head["nets"]:
        x = obs
        for i, (a, b) in enumerate(itertools.pairwise(sizes)):
            w, at = values[at : at + a * b].reshape(b, a), at + a * b
            x, at = x @ w.T + values[at : at + b], at + b
            if i + 2 < len(sizes):
                x = np.tanh(x)
        e = np.exp(x - x.max(1, keepdims=True))
        out = out + e / e.sum(1, keepdims=True) / len(head["nets"])
    assert at == len(values)
    return out


def test_file_gives_the_same_chances():
    torch.manual_seed(0)
    models = [model(), model((64,))]
    for m in models:
        # 막 만든 망은 확률이 모두 비슷해 시험이 되지 않는다
        last = max(k for k in m["net"] if k.startswith("pi.") and k.endswith("weight"))
        m["net"][last] = m["net"][last] * 300
    obs = torch.rand(200, DUEL_OBS) * 2 - 1
    want = []
    for m, hidden in zip(models, ([256, 256], [64]), strict=True):
        net = Net(hidden)
        net.load_state_dict(m["net"])
        want.append(net.pi(obs).softmax(-1).detach().numpy())
    assert np.ptp(want[0]) > 0.5
    data = pack(models)
    assert data[:4] == b"DUE1"
    size = struct.unpack("<I", data[4:8])[0]
    nets = [[175, 256, 256, 12], [175, 64, 12]]
    assert json.loads(data[8 : 8 + size]) == {"rules": 7, "obs": 1, "late": 16, "nets": nets}
    assert np.abs(probs(data, obs.numpy()) - np.mean(want, 0)).max() < 1e-3
    assert 220_000 < len(pack(models[:1])) < 240_000


def test_unusable_models_are_refused():
    with pytest.raises(ValueError):
        pack([model(), model(rules=8)])
    wrong = model((8,))
    wrong["net"]["pi.0.weight"] = torch.zeros(8, 200)
    with pytest.raises(ValueError):
        pack([wrong])
    broken = model((8,))
    broken["net"]["pi.0.weight"] = broken["net"]["pi.0.weight"] * 1e6
    with pytest.raises(ValueError):
        pack([broken])


def test_reads_both_kinds_of_files(tmp_path):
    m = model((8,))
    torch.save(m, tmp_path / "a.pt")
    (tmp_path / "a.bin").write_bytes(pack([m]))
    assert read(tmp_path / "a.pt") == read(tmp_path / "a.bin")


def test_constant_policy_never_moves():
    obs = np.random.default_rng(0).uniform(-1, 1, (5, DUEL_OBS)).astype(np.float32)
    assert (probs(constant(0), obs)[:, 0] > 0.999).all()
