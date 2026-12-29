import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib import MaskablePPO

from gym_wrapper import SimVecEnv
from networks import policy_kwargs
from widen import widen


def test_a_widened_model_acts_the_same_and_keeps_learning(tmp_path):
    env = SimVecEnv(8, seed=1)
    size = env.observation_space.shape[0]
    narrow = SimVecEnv(8, seed=1)
    narrow.observation_space = spaces.Box(-np.inf, np.inf, (size - 33,), np.float32)
    kw = {"policy_kwargs": policy_kwargs([16]), "device": "cpu", "n_steps": 16, "batch_size": 64}
    old = MaskablePPO("MlpPolicy", narrow, **kw)
    obs, mask = env.sim.reset_batch(5)
    o, m = torch.as_tensor(obs), torch.as_tensor(mask)
    loss = old.policy.evaluate_actions(o[:, :-33], m.int().argmax(1), m)[1].sum()
    loss.backward()
    old.policy.optimizer.step()
    old.num_timesteps = 777
    old.save(tmp_path / "best.zip")

    widen(tmp_path / "best.zip", tmp_path / "wide")
    new = MaskablePPO.load(tmp_path / "wide/best.zip", env=env, device="cpu")
    assert new.num_timesteps == 777
    with torch.no_grad():
        was = old.policy.get_distribution(o[:, :-33], m).distribution.probs
        now = new.policy.get_distribution(o, m).distribution.probs
    assert torch.allclose(was, now, atol=1e-6)
    first = new.policy.mlp_extractor.policy_net[0].weight
    assert (first[:, -33:] == 0).all()
    new.learn(256, reset_num_timesteps=False)
    assert (first[:, -33:] != 0).any() and new.num_timesteps > 777
