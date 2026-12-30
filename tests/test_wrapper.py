import maple_sim
import numpy as np
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks, is_masking_supported

from core.gym_wrapper import SimGymEnv, SimVecEnv
from evaluate import evaluate, random_policy, scripted


def test_gym_env_follows_the_api():
    check_env(SimGymEnv(), skip_render_check=True)


def test_vec_env_exposes_masks_and_episode_info():
    env = SimVecEnv(8)
    env.reset()
    assert is_masking_supported(env)
    rng = np.random.default_rng(0)
    total = np.zeros(8)
    seen = 0
    for _ in range(4000):
        masks = get_action_masks(env)
        assert masks.shape == (8, maple_sim.NUM_ACTIONS)
        _, rewards, dones, infos = env.step(np.where(masks, rng.random(masks.shape), -1).argmax(1))
        total += rewards
        for i in np.flatnonzero(dones):
            assert np.isclose(infos[i]["episode"]["r"], total[i], atol=1e-3)
            assert infos[i]["terminal_observation"].shape == (maple_sim.OBS_DIM,)
            assert infos[i]["result"]["outcome"] != "running"
            total[i] = 0.0
            seen += 1
    assert seen > 0


def test_model_only_picks_allowed_actions():
    env = SimVecEnv(4)
    model = MaskablePPO("MlpPolicy", env, n_steps=32, batch_size=64, device="cpu", seed=0)
    model.learn(256)
    obs = env.reset()
    for _ in range(300):
        masks = get_action_masks(env)
        actions, _ = model.predict(obs, action_masks=masks, deterministic=False)
        assert masks[np.arange(4), actions].all()
        obs, *_ = env.step(actions)


def test_evaluation_is_repeatable():
    a = evaluate(random_policy(), episodes=16)
    assert a == evaluate(random_policy(), episodes=16)
    assert sum(a["outcomes"].values()) == 16
    assert evaluate(scripted, episodes=16)["damage"] > a["damage"]


def test_blocked_altar_can_never_be_pressed():
    kw = {"seed": 3, "altar_start": (1.0, 0), "damage_mult": 3.0}
    seen = {}
    for block in (False, True):
        env = SimVecEnv(64, block_altar=block, **kw)
        env.reset()
        ready = 0
        for _ in range(100):
            masks = np.stack(env.env_method("action_masks"))
            ready += masks[:, 9].sum()
            env.step(np.where(masks[:, 9], 9, 1))
        seen[block] = ready
    assert seen[False] > 0 and seen[True] == 0
