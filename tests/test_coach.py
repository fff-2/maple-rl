import copy

import maple_sim
import numpy as np
import torch

from core.gym_wrapper import SimVecEnv
from methods.coach import (
    FIX,
    GOAL,
    GUARD,
    KEEP,
    Coach,
    Notes,
    Teacher,
    danger,
    split,
    targets,
    teach,
)


def policy():
    from sb3_contrib import MaskablePPO

    env = SimVecEnv(2, seed=1)
    return MaskablePPO(
        "MlpPolicy", env, seed=0, device="cpu", policy_kwargs={"net_arch": [32]}
    ).policy


def test_targets_prefer_the_better_action_when_sure():
    old = torch.full((3, maple_sim.NUM_ACTIONS), 1e-7)
    old[:, 2] = 1.0
    gain = torch.tensor([0.31, 1.0, 9.0])
    usual, better = torch.full((3,), 2), torch.full((3,), 7)
    goal = targets(old, usual, better, gain, weight=0.9, heat=0.5)
    torch.testing.assert_close(goal.sum(1), old.sum(1) * 0.1 + 0.9)
    assert (goal.argmax(1)[1:] == 7).all()
    assert goal[0, 7] < goal[1, 7] < goal[2, 7]


def test_teaching_moves_only_the_scenes_to_fix():
    rng = np.random.default_rng(0)
    p, n = policy(), 400
    obs = np.zeros((n, maple_sim.OBS_DIM), np.float32)
    obs[:, 0] = rng.uniform(-1, 1, n)
    kind = np.where(np.arange(n) % 2 == 0, FIX, KEEP)
    red = next(at for name, at, _ in maple_sim.obs_layout() if name == "red_skulls")
    obs[kind == FIX, red] = 1.0
    mask = np.ones((n, maple_sim.NUM_ACTIONS), bool)
    with torch.no_grad():
        before = p.get_distribution(torch.as_tensor(obs)).distribution.probs.numpy()
    usual = before.argmax(1)
    better = np.where(kind == FIX, 4, usual)
    notes = Notes("cpu")
    notes.add(obs, mask, kind.astype(np.int8), usual, better, (kind == FIX) * 2.0, np.arange(n))
    value = copy.deepcopy(p.mlp_extractor.value_net.state_dict())
    teach(p, notes.rows(), passes=300, batch=256, lr=3e-3, hold=1.0)
    with torch.no_grad():
        now = p.get_distribution(torch.as_tensor(obs)).distribution.probs.numpy()
    assert (now.argmax(1)[kind == FIX] == 4).mean() > 0.9
    assert np.abs(now - before)[kind == KEEP].max() < 0.1
    for k, v in p.mlp_extractor.value_net.state_dict().items():
        assert torch.equal(v, value[k])


def test_split_keeps_battles_apart():
    rows = {"env": torch.arange(40) % 20, "obs": torch.arange(40)}
    learn, test = split(rows)
    assert not set(learn["env"].tolist()) & set(test["env"].tolist())
    assert len(learn["env"]) + len(test["env"]) == 40


def test_look_keeps_the_usual_action_unless_better():
    from tools.export_actor import pack

    t = Teacher(16, 8, seed=5, depth=15, samples=1, check=2, threads=2, **GOAL)
    usual = t.mask.argmax(1)
    at = np.arange(16)
    better, gain, _ = t.look(pack([policy()], "basic", 1.5), at, usual)
    assert t.mask[at, better].all()
    assert ((gain > t.margin) == (better != usual)).all()
    assert not ((better == GUARD) & (usual != GUARD)).any()
    assert danger(t.obs).shape == (16,)


def test_coach_teaches_every_few_rollouts():
    from stable_baselines3.common.logger import Logger

    class Model:
        policy = policy()
        logger = Logger(None, [])

    c = Coach(Teacher(24, 8, seed=6, depth=5, samples=1, check=1, threads=2, **GOAL), 2, 3, 100.0)
    c.model = Model()
    seen = []
    for _ in range(5):
        c._on_rollout_start()
        seen.append(len(c.notes.parts))
    assert seen == [3, 3, 6, 6, 9]
