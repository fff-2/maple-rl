import numpy as np
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from train_ppo import RewardScale


def test_clear_reward_is_not_cut_off():
    env = RewardScale(SimVecEnv(2), 0.999)
    env.ret_rms.var = np.float64(6.6**2)
    assert np.allclose(env.normalize_reward(np.array([90.0, -100.0])), np.array([90, -100]) / 6.6)


def test_scale_survives_saving_and_loading(tmp_path):
    env = RewardScale(SimVecEnv(4), 0.999)
    env.measure_scale(MaskablePPO("MlpPolicy", env, device="cpu"), warm=20, steps=50)
    assert env.ret_rms.var > 0
    env.save_scale(tmp_path / "scale.json")
    other = RewardScale(SimVecEnv(4), 0.999)
    other.load_scale(tmp_path / "scale.json")
    assert other.ret_rms.var == env.ret_rms.var
    assert other.ret_rms.count == env.ret_rms.count
