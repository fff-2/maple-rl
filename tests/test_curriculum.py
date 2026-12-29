from collections import deque

import maple_sim

from train_ppo import Curriculum


class Log:
    def record(self, *_):
        pass


def run(clear: bool, start_hp: float, rounds: int, near_altar: bool = False) -> Curriculum:
    c = Curriculum(maple_sim.VecSim(1), 0.8, 0.1, 0.3)
    c.model = type("M", (), {"logger": Log()})()
    outcome = "clear" if clear else "deca_out"
    info = {"result": {"outcome": outcome, "start_hp": start_hp, "near_altar": near_altar}}
    for _ in range(rounds):
        c.locals = {"infos": [info] * Curriculum.BATTLES + [{}]}
        c._on_step()
        c._on_rollout_end()
    return c


def test_start_hp_rises_only_with_clears():
    assert run(True, 0.3, 1).max_hp == 0.35
    assert run(False, 0.3, 3).max_hp == 0.3


def test_easy_full_or_practice_battles_do_not_count():
    for hp, near in ((0.12, False), (1.0, False), (0.3, True)):
        c = run(True, hp, 3, near)
        assert c.max_hp == 0.3 and c.clears == deque()
