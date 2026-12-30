from types import SimpleNamespace

import pytest

from train_ppo import HeldRate, Levels, level, rate


class Sim:
    def set_levels(self, levels):
        self.levels = levels


def feed(c, n, won, **over):
    battle = {
        "outcome": "clear" if won else "dead",
        "level": c.now,
        "altar_missing": None,
        "few_skulls": None,
        "retry": None,
        "skulls": 2,
        "start_hp": 1.0,
        **over,
    }
    c.locals = {"infos": [{"result": battle}] * n + [{}]}
    c._on_step()


def test_levels_go_up_only_on_plain_wins_and_keep_the_old_ones():
    sim = Sim()
    levels = [level("3:0.1:0.1"), level("3:0.2:0.3"), level("1.5:0.2:0.3")]
    c = Levels(sim, levels, 0.6, 0.2, skulls=2)
    c.model = SimpleNamespace(logger=SimpleNamespace(record=lambda *a: None))
    assert sim.levels == [(1.0, 3.0, 0.1, 0.1)]
    # 쉬운 시작과 다른 난도의 승리는 세지 않는다
    for over in ({"start_hp": 0.5}, {"altar_missing": 0}, {"skulls": 5}, {"level": 1}):
        feed(c, 2000, True, **over)
    feed(c, 999, True)
    c._on_rollout_end()
    assert c.now == 0
    feed(c, 1, True)
    c._on_rollout_end()
    assert c.now == 1 and not c.clears
    assert sim.levels == [(0.2, 3.0, 0.1, 0.1), (0.8, 3.0, 0.2, 0.3)]
    feed(c, 1000, False)
    c._on_rollout_end()
    assert c.now == 1
    feed(c, 1000, True)
    c._on_rollout_end()
    feed(c, 1000, True)
    c._on_rollout_end()
    assert c.now == 2 and [round(x[0], 3) for x in sim.levels] == [0.1, 0.1, 0.8]


def test_cosine_rate_stays_high_first_and_ends_softly():
    line = [rate(x, 1e-3, 1e-4) for x in (1.0, 0.75, 0.5, 0.25, 0.0)]
    curve = [rate(x, 1e-3, 1e-4, cosine=True) for x in (1.0, 0.75, 0.5, 0.25, 0.0)]
    assert line[0] == curve[0] == 1e-3 and curve[-1] == pytest.approx(1e-4)
    assert line[2] == pytest.approx(curve[2])
    assert curve[1] > line[1] and curve[3] < line[3]


def test_held_rate_waits_for_the_last_level_but_not_forever():
    at_top = [False]
    r = HeldRate(lambda: at_top[0], 1e-3, 1e-4)
    assert r(1.0) == r(0.8) == 1e-3
    at_top[0] = True
    assert r(0.8) == 1e-3 and r(0.4) == pytest.approx(5.5e-4) and r(0.0) == pytest.approx(1e-4)
    late = HeldRate(lambda: False, 1e-3, 1e-4)
    assert late(0.6) == 1e-3 and late(0.5) == 1e-3 and late(0.25) == pytest.approx(5.5e-4)
