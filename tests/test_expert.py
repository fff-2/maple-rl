import json
import sys

import numpy as np
import torch
from sb3_contrib import MaskablePPO

import expert
from gym_wrapper import SimVecEnv
from networks import policy_kwargs


def test_the_guide_is_followed_unless_something_is_clearly_better():
    no = -np.inf
    scores = np.array([[1.0, 0.0, no], [0.5, 0.45, no], [0.0, 3.0, no]], np.float32)
    answer, weight = expert.answers(scores, np.array([1, 1, 0]), margin=0.1)
    assert answer.tolist() == [0, 1, 1]
    assert np.allclose(weight, [0.7, 0.225, 1.7])


def test_old_notes_are_overwritten(tmp_path):
    notes = expert.Notebook(4, 2, 3, "cpu")
    for k in range(3):
        notes.add(np.full((2, 2), k), np.ones((2, 3), bool), np.full(2, k), np.ones(2))
    assert len(notes) == 4
    assert sorted(set(notes.answer.tolist())) == [1, 2]
    obs, _, answer, _ = notes.draw(50)
    assert torch.equal(obs[:, 0], answer.float())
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
        "--updates": "2",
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
    assert before.observation_space.shape[0] == 407
