import maple_sim
import numpy as np
import torch

from methods.altar_rule import AT, ATTACK, IDLE, INTERACT, LEFT, RIGHT, AltarRule

RULE = AltarRule(go_hp=2.0, seek=-1)


def scene(base=ATTACK, mask=None, **values):
    obs = torch.zeros(1, maple_sim.OBS_DIM)
    for name, (offset, v) in values.items():
        obs[0, AT[name] + offset] = v
    allowed = torch.ones(1, maple_sim.NUM_ACTIONS, dtype=torch.bool)
    allowed[0, INTERACT] = False
    if mask is not None:
        allowed[0, mask] = True
    action, used = RULE(obs, allowed, torch.tensor([base]))
    return action.item(), used.item()


def test_it_only_speaks_when_an_altar_is_up():
    assert scene() == (ATTACK, False)
    # 이 설정은 실을 맞으러 가지 않는다
    assert scene(thread_danger=(18, 0.5), green_skulls=(0, 0.4)) == (ATTACK, False)


def test_it_walks_to_the_altar_and_presses():
    up = {"altar_active": (0, 1.0)}
    assert scene(**up, altar_rel_x=(0, 0.1)) == (RIGHT, True)
    assert scene(**up, altar_rel_x=(0, -0.1)) == (LEFT, True)
    assert scene(**up, altar_rel_x=(0, 0.0), mask=INTERACT) == (INTERACT, True)


def test_it_waits_for_a_thread_ahead_and_leaves_dodging_to_the_policy():
    way = {"altar_active": (0, 1.0), "altar_rel_x": (0, 0.1)}
    assert scene(**way, thread_danger=(17, 0.5)) == (IDLE, True)
    jump = 3
    assert scene(jump, **way) == (jump, False)


def test_answers_are_always_allowed_in_real_battles():
    sim = maple_sim.VecSim(64, seed=5, altar_start=(1.0, 0))
    obs, mask = sim.reset_batch(5)
    spoke = 0
    for _ in range(400):
        o, m = torch.as_tensor(obs), torch.as_tensor(mask)
        action, used = RULE(o, m, m.int().argmax(1))
        assert m[torch.arange(64), action].all()
        spoke += used.sum().item()
        obs, _, _, mask, _ = sim.step_batch(action.numpy().astype(np.int64))
    assert spoke > 1000


def test_sidestep_leaves_a_falling_thread_and_does_not_walk_into_one():
    rule = AltarRule(go_hp=0.0, seek=-1, dodge=True)

    def answer(base, near):
        obs = torch.zeros(1, maple_sim.OBS_DIM)
        for cell in near:
            obs[0, AT["thread_near"] + cell] = 0.5
        mask = torch.ones(1, maple_sim.NUM_ACTIONS, dtype=torch.bool)
        action, used = rule(obs, mask, torch.tensor([base]))
        return action.item(), used.item()

    assert answer(ATTACK, [6, 7, 8, 9, 10, 11]) == (LEFT, True)
    assert answer(ATTACK, [5, 6, 7, 8, 9]) == (RIGHT, True)
    assert answer(RIGHT, [10, 11]) == (IDLE, True)
    assert answer(ATTACK, [10, 11]) == (ATTACK, False)


def test_it_goes_to_a_thread_only_when_told_to():
    values = {"thread_danger": (18, 0.5), "green_skulls": (0, 0.4), "hp_ratio": (0, 0.2)}
    obs = torch.zeros(1, maple_sim.OBS_DIM)
    for name, (offset, v) in {
        **values,
        "scythe_timer": (0, 0.9),
        "is_grounded": (0, 1.0),
        "boss_hp_ratio": (0, 1.0),
    }.items():
        obs[0, AT[name] + offset] = v
    mask = torch.ones(1, maple_sim.NUM_ACTIONS, dtype=torch.bool)
    base = torch.tensor([ATTACK])
    assert AltarRule(hit_below=0.25)(obs, mask, base)[0].item() == RIGHT
    assert AltarRule(hit_below=0.1, free_hit=False)(obs, mask, base)[0].item() == ATTACK
    # 남은 해골이 정한 수보다 많으면 맞지 않는다. 5개면 세 번 맞아야 제단이 나온다
    assert AltarRule(hit_below=0.25, free_hit=False, lives=2)(obs, mask, base)[0].item() == RIGHT
    obs[0, AT["green_skulls"]] = 0.6
    assert AltarRule(hit_below=0.25, free_hit=False, lives=2)(obs, mask, base)[0].item() == ATTACK
    obs[0, AT["green_skulls"]] = 0.4
    # 보스를 거의 잡았으면 맞지 않는다
    rule = AltarRule(hit_below=0.25, free_hit=False, boss_above=0.4)
    for boss, answer in ((0.5, RIGHT), (0.3, ATTACK)):
        obs[0, AT["boss_hp_ratio"]] = boss
        assert rule(obs, mask, base)[0].item() == answer


def test_it_takes_early_hits_until_one_candle_is_missing():
    rule = AltarRule(hit_below=0.4, free_hit=False, bank=0.7, flush=45.0)

    def answer(hp, green, red, candles, scythe) -> bool:
        obs = torch.zeros(1, maple_sim.OBS_DIM)
        for name, v in {
            "hp_ratio": hp,
            "green_skulls": green / 5,
            "red_skulls": red / 5,
            "candle_ratio": candles,
            "scythe_timer": scythe / 150,
            "is_grounded": 1.0,
            "boss_hp_ratio": 1.0,
        }.items():
            obs[0, AT[name]] = v
        obs[0, AT["thread_danger"] + 18] = 0.5
        mask = torch.ones(1, maple_sim.NUM_ACTIONS, dtype=torch.bool)
        return rule(obs, mask, torch.tensor([ATTACK]))[0].item() == RIGHT

    assert answer(0.9, 5, 0, 0, 100) and answer(0.9, 4, 1, 1 / 3, 100)  # 두 번까지 미리 맞고
    assert not answer(0.9, 3, 2, 2 / 3, 100)  # 하나만 모자라면 HP가 떨어질 때까지 기다린다
    assert answer(0.3, 3, 2, 2 / 3, 100)
    assert answer(0.9, 3, 2, 2 / 3, 40)  # 낫이 오기 전에는 정화한다
    assert not answer(0.3, 5, 0, 0, 100) and not answer(0.9, 5, 0, 0, 40)
    assert answer(0.3, 2, 0, 0, 100) and not answer(0.9, 2, 0, 0, 100)  # 2개면 한 번으로 된다
