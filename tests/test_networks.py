import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import OBS_SPACE, SimVecEnv
from core.networks import NearZoom
from evaluate import evaluate, model_policy


def test_zoom_keeps_the_original_and_magnifies_small_values():
    x = torch.full((1, OBS_SPACE.shape[0]), 0.05)
    out = NearZoom(OBS_SPACE, 10.0)(x)
    assert out.shape == (1, 2 * OBS_SPACE.shape[0])
    assert torch.equal(out[:, : x.shape[1]], x)
    assert out[0, -1] > 0.4


def test_model_with_zoom_can_be_saved_and_evaluated(tmp_path):
    policy = {"net_arch": [32], "features_extractor_class": NearZoom}
    model = MaskablePPO(
        "MlpPolicy", SimVecEnv(4), n_steps=32, batch_size=64, device="cpu", policy_kwargs=policy
    )
    model.learn(128)
    model.save(tmp_path / "m.zip")
    loaded = MaskablePPO.load(tmp_path / "m.zip", device="cpu")
    a, b = (evaluate(model_policy(m), episodes=4) for m in (model, loaded))
    assert a == b
