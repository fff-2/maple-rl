import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from evaluate import evaluate, model_policy
from gym_wrapper import SimVecEnv
from memory import MemoryPolicy, MemoryPPO, advantages, load_model
from train_ppo import RewardScale


class Recall(VecEnv):
    """첫 스텝에만 보여 준 답을 다섯 스텝 뒤에 말해야 한다. 기억이 없으면 절반만 맞힌다."""

    LAST = 5

    def __init__(self, n=64):
        super().__init__(n, spaces.Box(-1, 1, (2,), np.float32), spaces.Discrete(3))
        self.rng = np.random.default_rng(0)
        self.t = np.zeros(n, int)
        self.answer = self.rng.integers(0, 2, n)

    def see(self):
        cue = np.where(self.t == 0, self.answer * 2.0 - 1.0, 0.0)
        return np.stack([cue, self.t / self.LAST], 1).astype(np.float32)

    def reset(self):
        return self.see()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        done = self.t == self.LAST
        reward = np.where(done, (self.actions == self.answer) * 1.0, 0.0)
        self.t = np.where(done, 0, self.t + 1)
        self.answer = np.where(done, self.rng.integers(0, 2, self.num_envs), self.answer)
        obs = self.see()
        infos = [{"terminal_observation": obs[i]} if done[i] else {} for i in range(len(done))]
        return obs, reward, done, infos

    def env_method(self, name, *args, indices=None, **kwargs):
        # 세 번째 행동은 항상 막혀 있다
        return [np.array([True, True, False])] * self.num_envs

    def close(self): ...
    def get_attr(self, name, indices=None):
        return [None if name == "render_mode" else self.env_method] * self.num_envs

    def set_attr(self, *args, **kwargs): ...
    def seed(self, seed=None):
        return []

    def env_is_wrapped(self, *args, **kwargs):
        return [False] * self.num_envs


def small(env, **kwargs):
    base = {"n_steps": 16, "batch_size": 256, "device": "cpu", "seed": 0}
    policy = {"memory": 32, "net_arch": {"pi": [32], "vf": [32]}}
    return MemoryPPO(MemoryPolicy, env, policy_kwargs=policy, **{**base, **kwargs})


def test_it_learns_to_remember():
    env = Recall()
    model = small(env, learning_rate=3e-3, gamma=0.9, n_epochs=4)
    model.learn(60_000)
    right = []
    play = model_policy(model)
    obs = env.reset()
    env.t[:] = 0
    env.answer = np.arange(64) % 2
    obs = env.see()
    for _ in range(Recall.LAST + 1):
        actions = play(None, obs, np.stack(env.env_method("")))
        answer = env.answer.copy()
        env.step_async(actions)
        obs, _, done, _ = env.step_wait()
        assert (actions < 2).all()
        right.append((actions == answer).mean())
    assert done.all() and right[-1] > 0.95


def test_whole_sequence_matches_step_by_step():
    policy = small(Recall()).policy
    obs = torch.rand(20, 6, 2)
    starts = torch.rand(20, 6) < 0.15
    logits, values, last = policy.unroll(obs, policy.blank(6), starts)
    state = policy.blank(6)
    for t in range(20):
        a, b, state = policy.unroll(obs[t : t + 1], state, starts[t : t + 1])
        assert torch.allclose(a[0], logits[t], atol=1e-5)
        assert torch.allclose(b[0], values[t], atol=1e-5)
    assert torch.allclose(state, last, atol=1e-5)
    # 새 전투는 이전 전투의 영향을 받지 않는다
    starts[:] = False
    starts[10] = True
    again = policy.unroll(obs[10:], policy.blank(6), starts[10:])[0]
    assert torch.allclose(policy.unroll(obs, policy.blank(6), starts)[0][10:], again, atol=1e-5)


def test_advantages_stop_at_the_end_of_a_battle():
    r, v = torch.tensor([[1.0], [2.0], [3.0]]), torch.tensor([[0.5], [0.4], [0.3]])
    starts = torch.tensor([[True], [False], [True]])
    out = advantages(r, v, starts, torch.tensor([9.0]), torch.tensor([False]), 0.9, 0.8)
    last = 3 + 0.9 * 9 - 0.3
    assert out[2].item() == pytest.approx(last)
    assert out[1].item() == pytest.approx(2 - 0.4)
    assert out[0].item() == pytest.approx(1 + 0.9 * 0.4 - 0.5 + 0.9 * 0.8 * 1.6)


def test_battles_train_save_and_load(tmp_path):
    env = RewardScale(SimVecEnv(16, seed=1, damage_mult=3.0, threads=2), 0.999)
    model = small(env)
    model.learn(512)
    model.save(tmp_path / "m.zip")
    same = load_model(tmp_path / "m.zip", device="cpu")
    assert isinstance(same, MemoryPPO)
    kw = {"episodes": 8, "damage_mult": 3.0}
    assert evaluate(model_policy(model), **kw) == evaluate(model_policy(same), **kw)
