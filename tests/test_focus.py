import maple_sim
import numpy as np

from methods.focus import AT, Focus, cells, td_errors, turned_worse


def test_td_errors_undo_the_advantage_sum():
    rng = np.random.default_rng(0)
    errors, starts = rng.normal(size=(50, 4)), (rng.random((50, 4)) < 0.1).astype(float)
    adv, last = np.zeros_like(errors), np.zeros(4)
    for t in reversed(range(50)):
        carry = 1.0 - starts[t + 1] if t < 49 else 0.0
        last = errors[t] + 0.9 * carry * last
        adv[t] = last
    assert np.allclose(td_errors(adv, starts, 0.9), errors)


def test_only_the_battle_at_the_start_counts():
    errors, starts = np.zeros((40, 3)), np.zeros((40, 3))
    errors[5] = -1.0
    errors[35] = -5.0
    starts[30, 1] = 1.0  # 뒤의 큰 손해는 다음 전투의 것이다
    starts[8, 2] = 1.0  # 끝나기 직전의 손해는 세지 않는다
    assert turned_worse(errors, starts, 10).tolist() == [6.0, 1.0, 0.0]


def test_cells_follow_skulls_and_boss_hp():
    obs = np.zeros((4, maple_sim.OBS_DIM))
    obs[:, AT["green_skulls"]] = [0.4, 0.2, 1.0, 0.2]
    obs[:, AT["red_skulls"]] = [0.0, 0.2, 0.0, 0.0]
    obs[:, AT["boss_hp_ratio"]] = [1.0, 0.95, 0.01, 0.5]
    assert cells(obs).tolist() == [9, 9, 30, 4]


def test_starts_move_to_where_errors_are_large():
    f = Focus(maple_sim.VecSim(1), 0.0, 0.5, {2: 0.5, 5: 0.5})
    w = f.weights()
    assert np.isclose(w.sum(), 1.0) and np.isclose(w[9], 0.25 + 0.5 / 40)
    f.size = np.ones(40)
    f.size[3] = 41.0
    w = f.weights()
    assert np.isclose(w[3], 0.5 * 41 / 80) and w[9] > 0.25 and w.min() > 0


def test_scenes_fade_out_before_the_end():
    f = Focus(maple_sim.VecSim(1), 0.25, 0.0, {2: 1.0})
    assert f.share(0.0) == f.share(0.8) == 0.25
    assert 0 < f.share(0.9) < 0.25 and f.share(0.95) == f.share(1.0) == 0.0


def test_progress_ignores_errors_that_do_not_change():
    f = Focus(maple_sim.VecSim(1), 0.0, 0.5, {2: 1.0}, progress=True)
    f.size, f.before = np.ones(40), np.ones(40)
    f.size[3] = f.before[3] = 50.0  # 늘 크기만 한 칸은 운이다
    f.size[7] = 0.5
    w = f.weights()
    assert np.isclose(w[7], 0.5) and w[3] < 1e-6
