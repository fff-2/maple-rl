from collections import deque

import maple_sim

from train_ppo import AltarPractice, Curriculum


class Log:
    def record(self, *_):
        pass


def run(clear: bool, start_hp: float, rounds: int, missing: int | None = None) -> Curriculum:
    c = Curriculum(maple_sim.VecSim(1), 0.8, 0.1, 0.3)
    c.model = type("M", (), {"logger": Log()})()
    outcome = "clear" if clear else "deca_out"
    info = {"result": {"outcome": outcome, "start_hp": start_hp, "altar_missing": missing}}
    for _ in range(rounds):
        c.locals = {"infos": [info] * Curriculum.BATTLES + [{}]}
        c._on_step()
        c._on_rollout_end()
    return c


def test_start_hp_rises_only_with_clears():
    assert run(True, 0.3, 1).max_hp == 0.35
    assert run(False, 0.3, 3).max_hp == 0.3


def test_easy_full_or_practice_battles_do_not_count():
    for hp, missing in ((0.12, None), (1.0, None), (0.3, 0)):
        c = run(True, hp, 3, missing)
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
