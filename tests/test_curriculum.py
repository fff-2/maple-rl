from collections import deque

import maple_sim
import numpy as np

from train_ppo import AltarPractice, Curriculum, EntropyDecay, FewLives, HealBonus, Retry


class Log:
    def record(self, *_):
        pass


def run(
    clear: bool, start_hp: float, rounds: int, missing=None, retry=None, few=None, skulls=5, count=5
) -> Curriculum:
    c = Curriculum(maple_sim.VecSim(1), 0.8, 0.1, 0.3, count)
    c.model = type("M", (), {"logger": Log()})()
    outcome = "clear" if clear else "deca_out"
    info = {
        "result": {
            "outcome": outcome,
            "start_hp": start_hp,
            "altar_missing": missing,
            "retry": retry,
            "few_skulls": few,
            "skulls": skulls,
        }
    }
    for _ in range(rounds):
        c.locals = {"infos": [info] * Curriculum.BATTLES + [{}]}
        c._on_step()
        c._on_rollout_end()
    return c


def test_start_hp_rises_only_with_clears():
    assert run(True, 0.3, 1).max_hp == 0.35
    assert run(False, 0.3, 3).max_hp == 0.3


def test_two_skull_training_counts_two_skull_battles():
    assert run(True, 0.3, 1, skulls=2, count=2).max_hp == 0.35
    assert run(True, 0.3, 1, skulls=2).max_hp == 0.3
    assert run(True, 0.3, 1, skulls=5, count=2).max_hp == 0.3


def test_easy_full_or_practice_battles_do_not_count():
    for hp, missing, retry, few in (
        (0.12, None, None, None),
        (1.0, None, None, None),
        (0.3, 0, None, None),
        (0.3, None, 7.0, None),
        (0.3, None, None, 2),
    ):
        c = run(True, hp, 3, missing, retry, few)
        assert c.max_hp == 0.3 and c.clears == deque()


def practice(purifies: int, missing: int, rounds: int) -> AltarPractice:
    c = AltarPractice(maple_sim.VecSim(1), 0.3)
    c.model = type("M", (), {"logger": Log()})()
    info = {"result": {"purifies": purifies, "altar_missing": missing}}
    for _ in range(rounds):
        c.locals = {"infos": [info] * AltarPractice.BATTLES + [{}]}
        c._on_step()
        c._on_rollout_end()
    return c


def test_altar_practice_moves_on_only_when_the_current_level_is_solved():
    assert practice(1, 0, 1).level == 1
    assert practice(0, 0, 3).level == 0
    assert practice(1, 0, 5).level == 1  # 쉬운 단계만 잘해서는 더 올라가지 않는다


def few_lives(purifies: int, skulls: int, rounds: int) -> FewLives:
    c = FewLives(maple_sim.VecSim(1), 0.3)
    c.model = type("M", (), {"logger": Log()})()
    info = {"result": {"purifies": purifies, "few_skulls": skulls, "outcome": "clear"}}
    for _ in range(rounds):
        c.locals = {"infos": [info] * FewLives.BATTLES + [{}]}
        c._on_step()
        c._on_rollout_end()
    return c


def test_few_lives_adds_skulls_only_when_the_altar_was_used():
    assert few_lives(1, 2, 1).stage == 1
    assert few_lives(0, 2, 3).stage == 0  # 제단 없이 이긴 것으로는 올라가지 않는다
    assert few_lives(1, 2, 5).stage == 1


def test_retries_fade_out_before_the_end():
    r = Retry(maple_sim.VecSim(1), 0.2)
    assert r.now(0.0) == r.now(0.5) == 0.2
    assert 0.0 < r.now(0.65) < 0.2
    assert r.now(0.8) == r.now(1.0) == 0.0


def test_exploration_bonus_shrinks_to_its_end_value():
    d = EntropyDecay(0.008, 0.001)
    assert d.now(0.0) == 0.008
    assert 0.001 < d.now(0.4) < 0.008
    assert abs(d.now(0.8) - 0.001) < 1e-9
    assert abs(d.now(1.0) - 0.001) < 1e-9


def test_heal_bonus_fades_to_zero():
    bonus = HealBonus(maple_sim.VecSim(1), 16.0)
    now = [bonus.now(x) for x in (0.0, 0.4, 0.6, 0.8, 1.0)]
    assert np.allclose(now, [16.0, 16.0, 8.0, 0.0, 0.0])
