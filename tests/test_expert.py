import json
import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from core.networks import policy_kwargs
from methods import expert


def test_the_guide_is_followed_unless_something_is_clearly_better():
    no = -np.inf
    scores = np.array([[1.0, 0.0, no], [0.5, 0.45, no], [0.0, 3.0, no]], np.float32)
    answer, gain = expert.answers(scores, np.array([1, 1, 0]), margin=0.1)
    assert answer.tolist() == [0, 1, 1]
    assert np.allclose(gain, [[0.9, 0, 0], [-0.05, 0, 0], [0, 2.9, 0]])


def test_part_of_the_scenes_come_from_the_battles_in_danger():
    rng = np.random.default_rng(0)
    hp = np.linspace(1.0, 0.0, 100)
    free = np.arange(0, 100, 2)
    got = expert.pick(free, hp, 20, 0.5, rng)
    assert len(set(got)) == 20 and set(got) <= set(free)
    assert set(free[-10:]) <= set(got)
    assert len(expert.pick(free, hp, 80, 0.5, rng)) == 50
    many = np.concatenate([expert.pick(free, hp, 10, 0.0, rng) for _ in range(300)])
    assert abs(hp[many].mean() - hp[free].mean()) < 0.03


def test_old_notes_are_overwritten(tmp_path):
    notes = expert.Notebook(4, 2, 3, "cpu")
    for k in range(3):
        notes.add(np.full((2, 2), k), np.ones((2, 3), bool), np.full((2, 3), k))
    assert len(notes) == 4
    assert sorted(set(notes.gain[:, 0].tolist())) == [1, 2]
    obs, _, gain = notes.draw(50)
    assert torch.equal(obs[:, 0], gain[:, 0])
    notes.save(tmp_path / "notes.pt")
    again = expert.Notebook(10, 2, 3, "cpu")
    again.load(tmp_path / "notes.pt")
    assert len(again) == 4
    assert torch.equal(again.obs[:4], notes.obs)


def test_an_older_model_plays_the_same_after_moving():
    env = SimVecEnv(4, seed=1, damage_mult=3.0)
    new = MaskablePPO("MlpPolicy", env, policy_kwargs=policy_kwargs([16]), device="cpu").policy
    old = MaskablePPO("MlpPolicy", env, policy_kwargs=policy_kwargs([16]), device="cpu").policy
    # 뒤쪽 다섯 칸이 없던 때의 모델
    for net in (old.mlp_extractor.policy_net, old.mlp_extractor.value_net):
        net[0].weight = torch.nn.Parameter(net[0].weight[:, :-5].clone())
    expert.take_over(new, old)
    obs = torch.rand(8, env.observation_space.shape[0])
    a = new.action_net(new.mlp_extractor.policy_net(obs))
    b = old.action_net(old.mlp_extractor.policy_net(obs[:, :-5]))
    assert torch.allclose(a, b, atol=1e-6)


def test_it_runs_and_saves(tmp_path, monkeypatch):
    monkeypatch.setattr(expert, "ROOT", tmp_path)
    env = SimVecEnv(4, seed=1, damage_mult=3.0)
    guide = MaskablePPO("MlpPolicy", env, policy_kwargs=policy_kwargs([8]), device="cpu")
    guide.save(tmp_path / "guide.zip")
    small = {
        "--guide": str(tmp_path / "guide.zip"),
        "--room": "500",
        "--reuse": "2",
        "--lead-rounds": "1",
        "--name": "x",
        "--net": "16",
        "--rounds": "2",
        "--n-envs": "16",
        "--rollout": "6",
        "--per-step": "8",
        "--depth": "5",
        "--eval-every": "2",
        "--eval-episodes": "4",
        "--threads": "2",
        "--device": "cpu",
    }
    monkeypatch.setattr(sys, "argv", ["expert.py", *(x for kv in small.items() for x in kv)])
    expert.main()
    rows = [json.loads(x) for x in (tmp_path / "runs/x/eval.jsonl").read_text().splitlines()]
    assert [r["round"] for r in rows] == [0, 2]
    before = MaskablePPO.load(tmp_path / "runs/x/best.zip", device="cpu")
    assert before.observation_space.shape[0] == sum(n for _, _, n in maple_sim.obs_layout())
