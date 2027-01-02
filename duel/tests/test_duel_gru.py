"""기억이 있는 정책. 진짜 시뮬레이터가 필요한 시험은 대전용 maple_sim이 있을 때만 돈다."""

import numpy as np
import pytest
import torch

from duel import evaluate, train
from duel.export import constant, load, pack, unpack
from duel.memory import Recurrent
from duel.tests.fake import FakeSim
from duel.train import DUEL_FULL, DUEL_OBS, GROUPS, Net, Pool, Trainer, losses, player

SMALL = "--device cpu --rollout 32 --batch 1024 --eval-every 0 --log-every 1000 --max-kl 0.1"
SMALL += " --hidden 32 --gru 16 --bptt 16"
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="그래픽 카드가 없다"))]  # fmt: skip


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    torch.set_num_threads(1)
    return tmp_path


def start(text: str, sim=FakeSim) -> Trainer:
    args = train.read_args(text.split())
    trainer = Trainer(args, sim, 7)
    train.write_config(args, 7, None)
    return trainer


@pytest.mark.parametrize("device", DEVICES)
def test_a_sequence_equals_single_steps(device):
    torch.manual_seed(0)
    net = Net([32], 16).to(device)
    obs = torch.randn(40, 9, DUEL_FULL, device=device)
    first = torch.randn(9, 16, device=device)
    fresh = torch.rand(40, 9, device=device) < 0.1
    fresh[:, 0] = False  # 한 번도 지우지 않는 행
    fresh[:, 1] = True  # 늘 지우는 행
    fresh[0, 2], fresh[0, 3], fresh[-1, 4] = True, False, True
    for forget in (fresh, torch.zeros_like(fresh)):
        h, want = first, []
        for x, f in zip(obs, forget, strict=True):
            logits, h = net.step(x, h, f)
            want.append(logits)
        out, inner = net.pi(obs[..., :DUEL_OBS], first, forget)
        assert torch.allclose(out, torch.stack(want), atol=1e-6)
        assert torch.allclose(inner[-1], h, atol=1e-5)
    # 지운 뒤에는 앞의 어떤 관측도 닿지 않는다
    other = obs.clone()
    other[:20] = 0
    fresh[20] = True
    a, b = (net.logits(o, first, fresh) for o in (obs, other))
    assert torch.allclose(a[20:], b[20:], atol=1e-6) and not torch.allclose(a[:20], b[:20])


def test_gradients_stop_where_memory_is_cleared():
    net = Recurrent(torch.nn.Identity(), 4, 8, torch.nn.Identity())
    x = torch.randn(10, 2, 4, requires_grad=True)
    fresh = torch.zeros(10, 2, dtype=torch.bool)
    fresh[6, 0] = True
    net(x, None, fresh)[0][-1].sum().backward()
    used = x.grad.abs().sum(-1) > 0
    assert used[:, 1].all() and used[6:, 0].all() and not used[:6, 0].any()


class Matches(FakeSim):
    """세 라운드마다 경기가 끝난다."""

    def reset_batch(self):
        self.played = np.zeros(self.n, int)
        return super().reset_batch()

    def end(self, i):
        self.played[i] += 1
        return super().end(i) | {"match_over": self.played[i] % 3 == 0}


@pytest.mark.parametrize("bptt", [16, 32])
@pytest.mark.parametrize("device", DEVICES)
def test_saved_chances_match_the_update(device, bptt):
    """갱신하기 직전에 다시 계산한 로그 확률이 모을 때와 같다."""
    text = f"main --envs 64 --steps 1e9 {SMALL} --bptt {bptt} --device {device}"
    t = start(text.replace("--device cpu", ""), Matches)
    for turn in range(3):
        t.collect()
        seen = []

        def spy(net, batch, clip, seen=seen):
            if not seen:
                logp = net.logits(batch["obs"], batch["pi_h"], batch["fresh"]).log_softmax(-1)
                seen.append(logp.gather(-1, batch["actions"][..., None])[..., 0] - batch["logp"])
                seen.append(batch["fresh"])
            return losses(net, batch, clip)

        before, train.losses = train.losses, spy
        try:
            value = t.net.value(t.data.obs, t.v_h, t.data.fresh)
            t.update()
        finally:
            train.losses = before
        assert seen[0].abs().max() < 1e-4, turn
        assert seen[0].shape[0] == bptt and seen[1][1:].any()
        assert torch.isfinite(value).all()
    # 예전의 나도 한 스텝씩 기억을 잇는다
    assert t.pool.h.abs().sum() > 0


def test_only_a_new_match_clears_the_memory():
    t = start(f"main --envs 8 --share 1 0 0 --steps 1e9 {SMALL}", Matches)
    assert t.data.fresh[-1].all()
    ends = []
    step = t.sim.step_batch

    def spy(actions):
        out = step(actions)
        ends.append(out[-1])
        return out

    t.sim.step_batch = spy
    t.collect()
    want = torch.zeros(33, 16, dtype=torch.bool)
    want[0] = True
    for i, episodes in enumerate(ends):
        for e in episodes:
            want[i + 1, 2 * e["env"] : 2 * e["env"] + 2] = bool(e["match_over"])
    assert torch.equal(t.data.fresh, want)
    rounds = t.data.dones.bool()
    assert (rounds & ~want[1:]).any() and (rounds & want[1:]).any()


def test_old_models_of_both_kinds_play_together():
    torch.manual_seed(0)
    nets = [Net([8], 6), Net([8, 8]), Net([8], 6), Net([8, 8])]
    pool = Pool([], 9, "cpu")
    for i, net in enumerate(nets):
        pool.add(i, net.state_dict())
    assert pool.draw(train.random.Random(3)) == [0, 1, 2, 3]
    chosen = [nets[k] for k in pool.chosen]
    obs = torch.randn(12, GROUPS * 5, DUEL_FULL)
    fresh = torch.rand(12, GROUPS * 5) < 0.2
    hs = [None] * GROUPS
    for x, f in zip(obs, fresh, strict=True):
        got = pool.logits(x, f)
        for g, net in enumerate(chosen):
            rows = slice(5 * g, 5 * g + 5)
            want, hs[g] = net.step(x[rows], hs[g], f[rows])
            assert torch.allclose(got[g], want, atol=1e-5)


def test_a_new_opponent_starts_with_nothing():
    pool = Pool([], 9, "cpu")
    for i in range(6):
        pool.add(i, Net([8], 6).state_dict())
    pool.draw(train.random.Random(0))
    for seed in range(1, 9):
        pool.logits(torch.randn(8, DUEL_FULL))
        before = list(pool.chosen)
        changed = pool.draw(train.random.Random(seed))
        assert changed == [g for g in range(GROUPS) if before[g] != pool.chosen[g]]
        for g in range(GROUPS):
            assert (pool.h[g] == 0).all() == (g in changed)


def test_the_learner_forgets_an_opponent_that_changed():
    t = start(f"main --envs 16 --share 0.5 0.5 0 --steps 1e9 {SMALL}", Matches)
    t.data.fresh[:] = False
    envs = np.zeros(16, bool)
    envs[[1, 9]] = True
    t.new_foe(envs)
    assert sorted(t.seats.mine[t.data.fresh[-1].numpy()]) == [2 + t.seats.learner[1], 18, 19]


class Recall:
    """첫 라운드의 첫 화면에만 정답이 보이고, 둘째 라운드에서만 묻는다. 상대는 아무 것도 하지 않는다."""

    LENGTH, CHOICES = 3, 4

    def __init__(self, num_envs, seed=0, bots=0, **_):
        assert bots == num_envs
        self.n, self.rng = num_envs, np.random.default_rng(seed)

    def set_foes(self, foes):
        pass

    def reset_batch(self):
        self.at = self.rng.integers(0, 2 * self.LENGTH, self.n)
        self.answer = self.rng.integers(0, self.CHOICES, self.n)
        self.score = np.zeros(self.n)
        return self.look(), np.ones(2 * self.n, bool)

    def look(self):
        obs = np.zeros((2 * self.n, DUEL_FULL), np.float32)
        new = np.flatnonzero(self.at == 0)
        obs[2 * new, self.answer[new]] = 1
        obs[2 * np.arange(self.n), 10 + self.at] = 1
        return obs

    def step_batch(self, actions):
        second = self.at >= self.LENGTH
        right = (actions[::2] == self.answer) * second
        self.score += right
        rewards = np.zeros(2 * self.n, np.float32)
        rewards[::2] = right
        self.at += 1
        done, over = self.at % self.LENGTH == 0, self.at == 2 * self.LENGTH
        episodes = [
            {"env": int(i), "winner": int(self.score[i] < self.LENGTH), "frames": 60,
             "timeout": False, "foe": f"라운드{1 + over[i]}", "varied": False,
             "match_over": bool(over[i])}
            for i in np.flatnonzero(done)
        ]  # fmt: skip
        self.at[over], self.score[over] = 0, 0
        self.answer[over] = self.rng.integers(0, self.CHOICES, over.sum())
        return self.look(), rewards, np.repeat(done, 2), np.ones(2 * self.n, bool), episodes


@pytest.mark.parametrize("gru", [16, 0])
def test_only_memory_solves_a_game_of_recall(gru):
    """라운드가 끝나도 기억이 이어지고, 그 기억을 거슬러 배운다."""
    text = f"recall --envs 64 --share 0 0 1 --steps 250000 {SMALL} --lr 3e-3 1e-3 --gru {gru}"
    t = start(text + " --entropy 0.01 0.001", Recall)
    t.run()
    won = t.tally.means()["win/bot_라운드2"]
    # 모르고 고르면 세 번 모두 맞힐 확률이 많아야 1/4이다
    assert won > 0.95 if gru else won < 0.35


def test_gru_training_saves_resumes_and_hunts(runs):
    t = start(f"main --envs 64 --steps 20000 --snap-every 5000 {SMALL}", Matches)
    t.run()
    again = start("main --resume --steps 30000", Matches)
    assert again.args.gru == 16 and again.data.fresh[-1].all()
    for a, b in zip(again.net.parameters(), t.net.parameters(), strict=True):
        assert torch.equal(a, b)
    again.run()
    last = runs / "main" / "last.pt"
    # 기억이 없는 사냥꾼이 기억이 있는 모델을 노리고, 둘 다 손님이 된다
    h = start(f"hunt --envs 64 --hunt {last} --steps 9000 {SMALL} --gru 0 --hidden 8 8", Matches)
    h.run()
    both = f"{last} {runs / 'hunt' / 'last.pt'}"
    m = start(f"mix --envs 64 --guests {both} --steps 9000 {SMALL}", Matches)
    m.run()
    assert len(m.pool.guests) == 2 and m.steps >= 9000
    with pytest.raises(ValueError):
        pack([load(last)])


@pytest.mark.parametrize("gru", [0, 16])
def test_hidden_habits_never_matter(runs, gru):
    t = start(f"main --envs 64 --steps 20000 --no-habits {SMALL} --gru {gru}", Matches)
    t.run()
    net = player(load(runs / "main" / "last.pt")["net"], "cpu")
    obs = torch.randn(3, 5, DUEL_FULL)
    other = obs.clone()
    other[..., train.HABITS] = 9
    assert torch.equal(net.logits(obs), net.logits(other))
    assert torch.equal(net.value(obs), net.value(other))
    other[..., 0] += 1
    assert not torch.equal(net.logits(obs), net.logits(other))


def test_reading_a_file_back():
    net = Net([8, 8])
    m = {"net": net.state_dict(), "rules": 7, "late": 16}
    back = unpack(pack([m]))
    assert (back["rules"], back["late"]) == (7, 16)
    obs = torch.randn(5, DUEL_FULL)
    assert torch.allclose(player(back["net"], "cpu").logits(obs), net.logits(obs), atol=2e-3)
    still = player(unpack(constant(3))["net"], "cpu")
    assert (still.logits(obs).argmax(-1) == 3).all()


# 진짜 시뮬레이터


def simulator():
    sim = pytest.importorskip("maple_sim")
    if not hasattr(sim, "DuelVecSim"):
        pytest.skip("대전이 없는 maple_sim이다")
    return sim


def test_habits_are_where_we_think():
    fields = {name: (at, n) for name, at, n in simulator().duel_obs_layout()}
    spans = [fields["habits"], fields["habits_known"]]
    assert spans[0][0] == train.HABITS.start and sum(spans[1]) == train.HABITS.stop


def strong(seed: int, gru: int = 0) -> dict:
    """한쪽으로 치우친 망. 막 만든 망끼리는 늘 반반이라 시험이 되지 않는다."""
    torch.manual_seed(seed)
    net = Net([32], gru)
    (net.pi.head if gru else net.pi)[-1].weight.data *= 100
    return {"net": net.state_dict(), "rules": simulator().duel_rules(), "late": 16}


def test_both_evaluations_agree():
    from duel import arena

    simulator()
    me = pack([strong(0)])
    for foe, late in [
        ("Random", 18),
        ("Rush", 18),
        (pack([strong(4)]), evaluate.LATE),
        (constant(10), evaluate.LATE),
    ]:
        a = evaluate.player(1024)(me, foe, late)
        b = arena.play(me, foe, 1024, late, seed=5, device="cpu")
        assert a["wins"] + a["draws"] + a["losses"] == b["rounds"] == 1024
        p = evaluate.score(a)
        # 두 번 잰 것의 차이이므로 오차가 √2배다. 네 번 견주니 넉넉히 4배로 본다
        assert abs(p - evaluate.score(b)) < 4 * (2 * max(p * (1 - p), 0.01) / 1024) ** 0.5
        assert b["rate"] == pytest.approx(evaluate.score(b))
        assert np.mean(b["by_round"][:2]) == pytest.approx(b["rate"])


def test_gru_models_fill_the_table():
    me = strong(0, 8)
    play = evaluate.player(4)
    rows = evaluate.table(play, me, {"예전": pack([strong(1)])}, {"사냥꾼": strong(2, 8)})
    # 연타 주기 두 가지가 하나로 줄고, 어긋낸 복사본 셋이 빠진다
    assert len(rows) == 26 - 1 - 3
    assert len(evaluate.hunt_table(play, pack([strong(1)]), me)) == 2
    with pytest.raises(ValueError):
        play(me, me, evaluate.LATE, 1)


def test_simple_ways_are_searched_against_a_gru():
    from duel import simple

    simulator()
    net = player(strong(0, 8)["net"], "cpu")
    found = simple.search(net, "cpu", 1, 160, 1000, 0)
    assert 0 <= found["rate"] <= 1 and found["rounds"] > 0


def test_gru_training_runs_on_the_simulator():
    sim = simulator()
    text = f"real --envs 40 --share 0.4 0.2 0.2 0.2 --breed-every 2 {SMALL} --steps 40000 --eval-every 30000"
    t = Trainer(train.read_args([*text.split(), "--eval-rounds", "4"]), sim.DuelVecSim, 7)
    t.run()
    assert np.isfinite(list(t.tally.means().values())).all()
    assert (t.dir / "eval.jsonl").exists()
