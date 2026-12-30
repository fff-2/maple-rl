import maple_sim
import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

from core.gym_wrapper import SimVecEnv
from core.memory import MemoryPolicy, MemoryPPO, ObjectView, advantages, load_model, object_slots
from evaluate import evaluate, model_policy
from tools.export_actor import pack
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


def small(env, objects=None, **kwargs):
    base = {"n_steps": 16, "batch_size": 256, "device": "cpu", "seed": 0}
    policy = {"objects": objects, "memory": 32, "net_arch": {"pi": [32], "vf": [32]}}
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


@pytest.mark.parametrize("objects", [False, True])
def test_battles_train_save_and_load(tmp_path, objects):
    env = RewardScale(SimVecEnv(16, seed=1, damage_mult=3.0, threads=2), 0.999)
    extra = {}
    if objects:
        slots = object_slots(maple_sim.obs_layout())
        extra["objects"] = {"size": 16, "layers": 1, "slots": slots}
    model = small(env, **extra)
    model.learn(512)
    model.save(tmp_path / "m.zip")
    same = load_model(tmp_path / "m.zip", device="cpu")
    assert isinstance(same, MemoryPPO)
    kw = {"episodes": 8, "damage_mult": 3.0}
    assert evaluate(model_policy(model), **kw) == evaluate(model_policy(same), **kw)


def test_object_order_does_not_matter():
    slots = object_slots(maple_sim.obs_layout())
    assert {k: (len(v), len(v[0])) for k, v in slots.items()} == {
        "threads": (24, 4),
        "zones": (6, 6),
        "minions": (4, 13),
        "projectiles": (16, 5),
        "mists": (4, 4),
    }
    torch.manual_seed(0)
    view = ObjectView(maple_sim.OBS_DIM, 16, 1, slots)
    obs = torch.rand(3, maple_sim.OBS_DIM)
    # 주변 상황은 같게 두고 물체의 자리만 바꾼다
    ask = torch.rand(3, 16)
    view.ask.forward = lambda _: ask
    cells = torch.tensor(slots["threads"])
    obs[:, cells[10:, 0]] = 0.0
    mixed = obs.clone()
    mixed[:, cells] = obs[:, cells[torch.randperm(24)]]
    assert torch.allclose(view(obs), view(mixed), atol=1e-5)
    # 없는 물체의 값은 영향을 주지 않고, 있는 물체의 값은 준다
    ghost, moved = obs.clone(), obs.clone()
    ghost[:, cells[15, 1]] = 0.7
    moved[:, cells[2, 1]] = -0.7
    assert torch.allclose(view(obs), view(ghost), atol=1e-6)
    assert not torch.allclose(view(obs), view(moved), atol=1e-3)


def test_reward_scale_is_measured_by_playing():
    """크기가 저장되지 않은 모델을 이어서 학습할 때 쓴다."""
    env = RewardScale(SimVecEnv(16, seed=1, damage_mult=3.0), 0.999)
    model = small(env)
    env.measure_scale(model, warm=5, steps=20)
    assert env.ret_rms.count > 100


def test_unsupported_settings_are_refused():
    env = Recall()
    with pytest.raises(ValueError):
        small(env, target_kl=0.01)
    with pytest.raises(ValueError):
        pack([small(env).policy], "basic", 3.0)


def test_pieces_side_by_side_equal_one_step_at_a_time():
    gru, rng = torch.nn.GRU(3, 5), torch.Generator().manual_seed(0)
    seen, state = torch.randn(40, 7, 3, generator=rng), torch.randn(1, 7, 5, generator=rng)
    for share in (0.0, 0.1, 1.0):
        starts = torch.rand(40, 7, generator=rng) < share
        out, last = MemoryPolicy.remember(gru, seen, state, starts)
        now, want = state, []
        for t in range(40):
            now = gru(seen[t : t + 1], now * (~starts[t])[None, :, None])[1]
            want.append(now[0])
        assert torch.allclose(out, torch.stack(want), atol=1e-6)
        assert torch.allclose(last, now, atol=1e-6)
