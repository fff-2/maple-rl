import torch
from sb3_contrib import MaskablePPO
from test_taught import make, weights

from methods.taught import GuidedPPO


def always(action):
    """어떤 장면에서도 그 행동을 시키는 규칙"""

    def rule(obs, mask, base):
        return torch.full_like(base, action), mask[:, action]

    return rule


def test_without_a_rule_or_after_it_ends_it_is_plain_ppo():
    plain = make(MaskablePPO)
    plain.learn(256)
    mixed = make(GuidedPPO)
    mixed.learn(256)
    zero = make(GuidedPPO)
    zero.guide(always(5), 0.0, 1.0)
    zero.learn(256)
    # 세기가 거의 0이면 따로 쓴 학습 단계도 보통의 PPO와 같아야 한다
    tiny = make(GuidedPPO)
    tiny.guide(always(5), 1e-12, 1.0)
    tiny.learn(256)
    want = weights(plain)
    for m in (mixed, zero, tiny):
        assert all(torch.allclose(v, want[k], atol=1e-5) for k, v in weights(m).items())


def test_the_rule_is_learned_but_not_to_certainty_and_fades(tmp_path):
    model = make(GuidedPPO, learning_rate=3e-3)
    model.guide(always(5), 30.0, 0.5)
    obs = model.env.reset()
    mask = torch.as_tensor(model.env.env_method("action_masks"))

    def chance():
        dist = model.policy.get_distribution(torch.as_tensor(obs), action_masks=mask)
        return dist.distribution.probs[:, 5].mean().item()

    before = chance()
    model.learn(2048)
    assert before < 0.3 < chance() < 0.95
    assert model.alpha() == 0.0
    model.save(tmp_path / "m.zip")
    MaskablePPO.load(tmp_path / "m.zip", device="cpu")
