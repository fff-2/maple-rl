import numpy as np
import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from core.networks import policy_kwargs
from methods.expert import Notebook
from methods.taught import TaughtPPO


def make(kind=TaughtPPO, **kwargs):
    env = SimVecEnv(8, seed=1, damage_mult=3.0)
    small = {"n_steps": 16, "batch_size": 32, "n_epochs": 2, "device": "cpu", "seed": 0}
    return kind("MlpPolicy", env, policy_kwargs=policy_kwargs([16]), **{**small, **kwargs})


def weights(model):
    return {k: v.clone() for k, v in model.policy.state_dict().items()}


def always(action: int, model):
    """어떤 장면에서도 `action`이 답인 노트"""
    size, actions = model.observation_space.shape[0], model.action_space.n
    notes = Notebook(256, size, actions, "cpu")
    obs = np.random.default_rng(0).uniform(-1, 1, (256, size)).astype(np.float32)
    notes.add(obs, np.ones((256, actions), bool), np.tile(np.eye(actions)[action], (256, 1)))
    return notes


def test_without_teaching_it_is_plain_ppo():
    # 행동을 뽑는 난수를 함께 쓰므로 만들고 나서 바로 배운다
    plain = make(MaskablePPO)
    plain.learn(256)
    mixed = make()
    mixed.learn(256)
    zero = make()
    zero.teach(always(5, zero), 0.0, 0.0, 1.0, warmup=0, batch=64)
    zero.learn(256)
    want = weights(plain)
    for m in (mixed, zero):
        assert all(torch.allclose(v, want[k], atol=1e-5) for k, v in weights(m).items())


def test_only_the_value_network_learns_at_first():
    model = make()
    model.teach(always(5, model), 1.0, 1.0, 1.0, warmup=2, batch=64)
    before = weights(model)
    model.learn(256)
    moved = {k for k, v in weights(model).items() if not torch.equal(v, before[k])}
    assert moved
    assert all("value" in k for k in moved)
    model.learn(128, reset_num_timesteps=False)
    assert not torch.equal(model.policy.action_net.weight, before["action_net.weight"])


def test_answers_are_learned_and_the_weight_falls(tmp_path):
    model = make(learning_rate=3e-3)
    notes = always(5, model)
    notes.save(tmp_path / "notes.pt")
    model.teach(Notebook.open(tmp_path / "notes.pt", "cpu"), 30.0, 0.0, 0.5, warmup=0, batch=64)
    seen = []
    train = model.train
    model.train = lambda: (seen.append(model.alpha()), train())
    model.learn(5120)
    assert np.allclose(seen[:3], [28.5, 27, 25.5]) and seen[-1] == 0.0
    obs, mask, *_ = notes.draw(64)
    logits = model.policy.get_distribution(obs, action_masks=mask).distribution.logits
    assert (logits.argmax(1) == 5).float().mean() > 0.9
    del model.train
    model.save(tmp_path / "m.zip")
    MaskablePPO.load(tmp_path / "m.zip", device="cpu")
