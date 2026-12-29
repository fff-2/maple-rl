import json
import sys

import numpy as np
import torch
from sb3_contrib import MaskablePPO

import expert
from gym_wrapper import SimVecEnv
from networks import policy_kwargs


def test_better_actions_get_more_probability():
    scores = torch.tensor([[1.0, 0.7, -torch.inf], [0.5, 0.5, -torch.inf]])
    prior = torch.tensor([[0.5, 0.5, 0.0], [0.9, 0.1, 0.0]])
    p = expert.targets(scores, prior, 0.3)
    assert torch.all(p[:, 2] == 0.0)
    assert torch.allclose(p.sum(1), torch.ones(2))
    assert torch.isclose(p[0, 0] / p[0, 1], torch.tensor(np.e, dtype=torch.float32))
    # 점수가 같으면 원래 확률을 거의 그대로 둔다
    assert abs(p[1, 0] - 0.9) < 0.03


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
    small = {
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
