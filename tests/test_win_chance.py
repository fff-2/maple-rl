import json
import struct

import numpy as np
import torch

from tools import win_chance as w


def test_conditions_match_the_battles_asked_for():
    got = w.cases(4000)
    assert sum(n for _, _, n in got) == 4000
    assert {(e, m) for e, m, _ in got} == {(e, m) for e in (False, True) for m, _ in w.MULTS}
    assert w.extra(True, 1.0) == [1.0, 0.0]


def test_learns_how_often_a_state_wins():
    """이긴 비율이 다른 두 상황을 섞어 주면 그 비율을 말한다."""
    rng = np.random.default_rng(0)
    side = rng.integers(0, 2, 20_000)
    x = torch.as_tensor(np.stack([side, rng.random(20_000)], 1), dtype=torch.float32)
    y = torch.as_tensor(rng.random(20_000) < np.where(side, 0.8, 0.3)).float()
    net, _ = w.fit(x, y, np.arange(20_000), [16], epochs=60, lr=1e-2, decay=0.0)
    p = net(torch.tensor([[0.0, 0.5], [1.0, 0.5]])).sigmoid()
    assert abs(p[0] - 0.3) < 0.04 and abs(p[1] - 0.8) < 0.04


def test_file_holds_every_weight():
    data = w.pack([w.WinNet([5, 4, 1])] * 2, "basic", 1.5)
    assert data[:4] == b"WIN1"
    (n,) = struct.unpack("<I", data[4:8])
    assert json.loads(data[8 : 8 + n])["nets"] == [[5, 4, 1]] * 2
    assert len(data) - 8 - n == 2 * 2 * (5 * 4 + 4 + 4 + 1)
