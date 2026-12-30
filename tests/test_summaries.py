import maple_sim
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO

from gym_wrapper import SimVecEnv
from memory import MemoryPolicy, MemoryPPO
from networks import PictureSummary, policy_kwargs

SMALL = {"n_steps": 16, "batch_size": 64, "n_epochs": 2, "device": "cpu", "seed": 0}
AT = {n: i for n, i, _ in maple_sim.obs_layout()}


def make(summary):
    env = SimVecEnv(8, seed=1, damage_mult=3.0)
    return MaskablePPO(
        "MlpPolicy", env, policy_kwargs=policy_kwargs([16], summary=summary), **SMALL
    )


@pytest.mark.parametrize("summary", ["objects", "picture"])
def test_summaries_learn_and_load(summary, tmp_path):
    model = make(summary)
    parts = {k: v.clone() for k, v in model.policy.state_dict().items() if "extractor" in k}
    model.learn(256)
    now = model.policy.state_dict()
    for side in ("pi_features_extractor", "vf_features_extractor"):
        assert any(not torch.equal(v, now[k]) for k, v in parts.items() if k.startswith(side))
    model.save(tmp_path / "m.zip")
    obs, mask = model.env.reset(), np.ones((8, 15), bool)
    again = MaskablePPO.load(tmp_path / "m.zip", device="cpu")
    want = model.predict(obs, action_masks=mask, deterministic=True)[0]
    assert (again.predict(obs, action_masks=mask, deterministic=True)[0] == want).all()


def test_the_picture_shows_a_thread_where_it_lands():
    see = PictureSummary(make(None).observation_space)
    obs = torch.zeros(1, see.features_dim - 64)
    obs[0, AT["threads"] : AT["threads"] + 4] = torch.tensor([1.0, 280 / 1792, 0.0, 0.0])
    threads, zones, mists = see.paint(obs)[0]
    assert threads[0].nonzero().flatten().tolist() == [42]  # 오른쪽으로 280px, 지금
    assert not threads[1:].any() and not zones.any() and not mists.any()


def test_apart_memories_do_not_touch_each_other():
    env = SimVecEnv(8, seed=1, damage_mult=3.0)
    kwargs = {**policy_kwargs([16]), "memory": 8, "apart": True}
    model = MemoryPPO(MemoryPolicy, env, policy_kwargs=kwargs, **SMALL)
    policy = model.policy
    obs, none = (
        torch.randn(4, 8, env.observation_space.shape[0]),
        torch.zeros(4, 8, dtype=torch.bool),
    )
    state = policy.blank(8)
    assert state.shape == (1, 8, 16)
    logits, values, after = policy.unroll(obs, state, none)
    state[..., 8:] = 1.0  # 가치 쪽 기억만 바꾼다
    other_logits, other_values, _ = policy.unroll(obs, state, none)
    assert torch.equal(logits, other_logits)
    assert not torch.equal(values, other_values)
    # 나눠 돌려도 이어 돌린 것과 같다
    half = policy.unroll(obs[:2], policy.blank(8), none[:2])[2]
    assert torch.allclose(policy.unroll(obs[2:], half, none[2:])[2], after, atol=1e-5)
    model.learn(256)
