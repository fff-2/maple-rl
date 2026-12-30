import itertools
import json
import struct

import numpy as np
import pytest
import torch
from gymnasium import spaces
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from core.networks import policy_kwargs
from tools.export_actor import pack


def policy(**kwargs):
    obs = spaces.Box(-1, 1, (6,), np.float32)
    return MaskableActorCriticPolicy(obs, spaces.Discrete(3), lambda _: 0.0, **kwargs)


def test_file_gives_the_same_choice():
    nets = [policy(**policy_kwargs([8, 5])), policy(**policy_kwargs([7]))]
    data = pack(nets, "basic", 3.0)
    assert data[:4] == b"MLP1"
    size = struct.unpack("<I", data[4:8])[0]
    head = json.loads(data[8 : 8 + size])
    assert head == {"class": "basic", "damage_mult": 3.0, "nets": [[6, 8, 5, 3], [6, 7, 3]]}

    values = np.frombuffer(data[8 + size :], "<f2").astype(np.float32)
    obs = np.random.default_rng(0).uniform(-1, 1, (20, 6)).astype(np.float32)
    at = 0
    for net, sizes in zip(nets, head["nets"], strict=True):
        x = obs
        for i, (a, b) in enumerate(itertools.pairwise(sizes)):
            w, at = values[at : at + a * b].reshape(b, a), at + a * b
            x, at = x @ w.T + values[at : at + b], at + b
            if i + 2 < len(sizes):
                x = np.tanh(x)
        with torch.no_grad():
            want = net.get_distribution(torch.from_numpy(obs)).distribution.probs.numpy()
        got = np.exp(x) / np.exp(x).sum(1, keepdims=True)
        assert np.allclose(got, want, atol=2e-3)
    assert at == len(values)


def test_unsupported_networks_are_refused():
    with pytest.raises(ValueError):
        pack([policy(**policy_kwargs([8], zoom=10.0))], "basic", 3.0)
    with pytest.raises(ValueError):
        pack([policy(activation_fn=torch.nn.ReLU, **policy_kwargs([8]))], "basic", 3.0)
