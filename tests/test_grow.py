import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from core.networks import policy_kwargs
from tools.grow import distill, heads, teach


def test_student_moves_toward_the_teacher():
    env = SimVecEnv(32)
    torch.manual_seed(0)
    teacher = MaskablePPO("MlpPolicy", env, policy_kwargs=policy_kwargs([32]), device="cpu", seed=1)
    student = MaskablePPO(
        "MlpPolicy", env, policy_kwargs=policy_kwargs([64, 64], 10.0), device="cpu", seed=2
    )
    # 갓 만든 모델은 모든 행동의 확률이 비슷하므로 원래 모델을 뚜렷하게 만든다
    with torch.no_grad():
        teacher.policy.action_net.weight *= 300.0
    obs, mask = env.sim.reset_batch(0)
    obs, mask = torch.as_tensor(obs), torch.as_tensor(mask)

    def gap() -> float:
        with torch.no_grad():
            a, b = heads(teacher.policy, obs, mask)[0], heads(student.policy, obs, mask)[0]
            return float((a.softmax(-1) * (a - b)).sum(-1).mean())

    before = gap()
    distill([teacher], student, env, rounds=60, n_steps=16, epochs=4, batch=128, lr=1e-3)
    assert before > 0.05
    assert gap() < before / 3


def test_teachers_are_averaged_and_keep_blocked_actions_out():
    env = SimVecEnv(4)
    models = [
        MaskablePPO("MlpPolicy", env, policy_kwargs=policy_kwargs([16]), device="cpu", seed=s)
        for s in (1, 2)
    ]
    obs, mask = map(torch.as_tensor, env.sim.reset_batch(0))
    with torch.no_grad():
        both = teach(models, obs, mask)[0].softmax(-1)
        each = [heads(m.policy, obs, mask)[0].softmax(-1) for m in models]
    assert torch.allclose(both, (each[0] + each[1]) / 2, atol=1e-5)
    assert float(both[~mask].max()) == 0.0


def test_values_come_only_from_the_chosen_critics():
    env = SimVecEnv(4)
    models = [MaskablePPO("MlpPolicy", env, device="cpu", seed=s) for s in (1, 2)]
    obs, mask = map(torch.as_tensor, env.sim.reset_batch(0))
    with torch.no_grad():
        value = teach(models, obs, mask, critics=models[1:])[1]
        assert torch.equal(value, heads(models[1].policy, obs, mask)[1])
        assert not torch.equal(value, teach(models, obs, mask)[1])
