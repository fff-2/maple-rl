import maple_sim
import numpy as np
import pytest
import torch
from sb3_contrib import MaskablePPO
from test_taught import make, weights

from core.mirror import LEFT, RIGHT, Mirror, MirrorPPO, Tutor

AT = {n: (i, k) for n, i, k in maple_sim.obs_layout()}
SIZE = sum(k for _, k in AT.values())


def scenes(steps=600):
    sim = maple_sim.VecSim(32, seed=7, damage_mult=3.0, random_threads=1.0, random_start=1.0)
    obs, mask = sim.reset_batch(7)
    rng, seen = np.random.default_rng(0), []
    for _ in range(steps):
        seen.append((obs.copy(), mask.copy()))
        action = np.array([rng.choice(np.flatnonzero(m)) for m in mask])
        obs, _, _, mask, _ = sim.step_batch(action)
    return (torch.as_tensor(np.concatenate(v)) for v in zip(*seen, strict=True))


def test_flipping_twice_changes_nothing():
    m, (obs, mask) = Mirror(SIZE), scenes(100)
    assert torch.equal(m.obs(m.obs(obs)), obs)
    assert torch.equal(m.by_action(m.by_action(mask)), mask)
    assert m.action(torch.tensor([LEFT, RIGHT, 5])).tolist() == [RIGHT, LEFT, 5]


def test_flipped_scenes_agree_with_themselves():
    """따로 적힌 두 항목이 뒤집은 뒤에도 서로 맞는가: 공격 범위와 자리마다의 위험, 벽까지의 거리와 자리."""
    m, (obs, _) = Mirror(SIZE), scenes()

    def part(o, name, width=1):
        at, count = AT[name]
        return o[:, at : at + count].reshape(len(o), -1, width)

    assert (part(obs, "zones", 6)[:, :, 0] > 0).any()
    for o in (obs, m.obs(obs)):
        x = (part(o, "player_x")[:, 0, 0] + 1) * 896
        danger = part(o, "attack_danger")[:, :, 0]
        beyond = danger == -1
        left, right = beyond[:, :16].sum(1), beyond[:, 17:].sum(1)
        assert ((left > right) == (x < 896))[left != right].all()
        # 막히지 않은 칸이 위험하면 그쪽에 공격 범위가 있다
        zones = torch.cat([part(o, "zones", 6), part(o, "zones_far", 6)], 1)
        on_left = ((zones[:, :, 0] > 0) & (zones[:, :, 1] < 0)).any(1)
        assert on_left[(danger[:, :16] > 0).any(1)].all()
        threads = torch.cat([part(o, "threads", 4), part(o, "threads_far", 4)], 1)
        near = part(o, "thread_danger")[:, :, 0]
        there = threads[:, :, 0] > 0
        only_right = there.any(1) & (~there | (threads[:, :, 1:3].amin(2) > 0.05)).all(1)
        assert not (near[only_right][:, :16] > 0).any()


def test_what_follows_an_action_flips_with_the_action():
    m, (obs, mask) = Mirror(SIZE), scenes()
    flipped, turned = m.obs(obs), m.by_action(mask)
    for name in ("after_thread", "after_attack", "after_mist", "after_slack"):
        at, count = AT[name]
        a, b = obs[:, at : at + count], flipped[:, at : at + count]
        assert torch.equal(a[:, LEFT], b[:, RIGHT]) and torch.equal(a[:, RIGHT], b[:, LEFT])
        rest = [k for k in range(count) if k not in (LEFT, RIGHT)]
        assert torch.equal(a[:, rest], b[:, rest])
    at = AT["after_thread"][0]
    for o, can in ((obs, mask), (flipped, turned)):
        assert torch.equal(o[:, at + LEFT] == -1, ~can[:, LEFT])
        assert torch.equal(o[:, at + RIGHT] == -1, ~can[:, RIGHT])


def test_without_the_mirror_it_is_plain_ppo():
    plain = make(MaskablePPO)
    plain.learn(256)
    same = make(MirrorPPO)
    same.learn(256)
    want = weights(plain)
    assert all(torch.allclose(v, want[k], atol=1e-5) for k, v in weights(same).items())


def test_both_sides_are_learned(tmp_path):
    model = make(MirrorPPO)
    model.use_mirror()
    before = weights(model)
    model.learn(256)
    assert any(not torch.equal(v, before[k]) for k, v in weights(model).items())
    logged = model.logger.name_to_value
    assert np.isfinite(logged["train/mirror_kl"])
    model.save(tmp_path / "m.zip")
    MaskablePPO.load(tmp_path / "m.zip", device="cpu")


@pytest.mark.parametrize("name", ["player_x", "boss_rel_x", "altar_rel_x"])
def test_places_change_sides(name):
    m, (obs, _) = Mirror(SIZE), scenes(20)
    at = AT[name][0]
    assert torch.equal(m.obs(obs)[:, at], -obs[:, at])


def test_guessing_never_lets_the_policy_see_the_answer():
    model = make(MirrorPPO)
    first = model.policy.mlp_extractor.policy_net[0]
    looks = slice(AT["after_thread"][0], AT["later_skill_cd"][0])
    with torch.no_grad():
        first.weight[:, looks] = 0.0
    model.use_mirror()
    model.use_guess(0.5)
    before = weights(model)
    model.learn(512)
    after = weights(model)
    assert not first.weight[:, looks].any()
    assert not torch.equal(
        after["mlp_extractor.policy_net.0.weight"], before["mlp_extractor.policy_net.0.weight"]
    )
    assert model.guess.head.weight.any()


def test_a_student_moves_toward_its_tutor():
    def gap(follow):
        torch.manual_seed(0)
        looks = slice(AT["after_thread"][0], AT["later_skill_cd"][0])
        student, tutor = make(MirrorPPO), make(MaskablePPO).policy
        with torch.no_grad():
            tutor.action_net.bias[3] += 2.0  # 선생은 점프를 유난히 좋아한다
            student.policy.mlp_extractor.policy_net[0].weight[
                :, AT["after_thread"][0] : AT["later_skill_cd"][0]
            ] = 0.0
        student.use_mirror()
        student.use_guess(0.0)
        student.use_tutor(tutor, follow, 1.0)
        student.learn(2048)
        obs, mask = scenes(20)
        assert not student.policy.mlp_extractor.policy_net[0].weight[:, looks].any()
        return student.tutor.loss(student.policy, obs, mask).item()

    assert gap(20.0) < gap(1e-9) * 0.9


def test_the_tutor_steps_back_from_where_training_resumed():
    tutor = Tutor(make(MaskablePPO).policy, 2.0, 0.5, first=900)
    assert [tutor.coef(n, 1000) for n in (900, 925, 950, 1000)] == [2.0, 1.0, 0.0, 0.0]


def test_a_resumed_student_still_hears_its_tutor():
    student = make(MirrorPPO)
    with torch.no_grad():
        student.policy.mlp_extractor.policy_net[0].weight[
            :, AT["after_thread"][0] : AT["later_skill_cd"][0]
        ] = 0.0
    student.num_timesteps = 100_000
    student.use_mirror()
    student.use_guess(0.0)
    student.use_tutor(make(MaskablePPO).policy, 1.0, 10.0)  # 끝까지 0이 되지 않게
    student.learn(512, reset_num_timesteps=False)
    assert student.logger.name_to_value["train/tutor_coef"] > 0.0
    assert "train/tutor_gap" in student.logger.name_to_value
