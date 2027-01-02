import itertools
import json

import numpy as np
import pytest
import torch

from duel import evaluate, tables, train
from duel.export import load, read
from duel.tests.fake import FakeSim
from duel.train import Net, Pool, Rollout, Seats, Tally, Trainer, advantages, losses

SMALL = (
    "--device cpu --envs 64 --rollout 32 --hidden 32 --batch 1024 --eval-every 0 --log-every 1000"
)
SMALL += " --lr 3e-3 1e-3 --entropy 0.01 0.001 --max-kl 0.1"


@pytest.fixture(autouse=True)
def runs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    torch.set_num_threads(1)
    return tmp_path


def start(text: str, rules: int = 7) -> Trainer:
    args = train.read_args(text.split())
    trainer = Trainer(args, FakeSim, rules)
    train.write_config(args, rules, None)
    return trainer


def test_every_row_has_one_owner():
    s = Seats(1024, [0.5, 0.3, 0.2])
    bot_rows = np.arange(s.bots) * 2 + 1
    rows = np.concatenate([s.mine, s.old_rows, bot_rows])
    assert sorted(rows) == list(range(2048))
    assert (s.bots, s.past) == (205, 308) and len(s.old_rows) == s.past
    # 예전의 나와는 두 자리를 반씩 맡는다
    assert (s.old_rows % 2).mean() == 0.5
    assert np.array_equal(Seats(8, [0, 0, 1]).mine, np.arange(8) * 2)
    assert len(Seats(8, [1, 0, 0]).mine) == 16
    with pytest.raises(ValueError):
        Seats(6, [0, 1, 0])
    with pytest.raises(ValueError):
        Seats(8, [0, 0, 0])


def test_advantages_match_the_definition():
    torch.manual_seed(0)
    steps, gamma, lam = 9, 0.9, 0.8
    r, v = torch.randn(steps, 3), torch.randn(steps + 1, 3)
    done = torch.zeros(steps, 3)
    done[4, 1] = done[8, 2] = 1
    got = advantages(r, done, v, gamma, lam)
    for row in range(3):
        for t in range(steps):
            want, weight = 0.0, 1.0
            for k in range(t, steps):
                end = done[k, row] == 1
                want += weight * (r[k, row] + (0 if end else gamma * v[k + 1, row]) - v[k, row])
                weight *= gamma * lam
                if end:
                    break
            assert got[t, row] == pytest.approx(float(want), abs=1e-5)


def batch(n: int = 40) -> dict:
    return {
        "obs": torch.randn(n, train.DUEL_FULL),
        "live": torch.arange(n) % 4 != 0,
        "actions": torch.randint(0, 12, (n,)),
        "logp": torch.full((n,), -2.5),
        "adv": torch.randn(n),
        "returns": torch.randn(n),
    }


def test_dead_steps_only_teach_the_value():
    torch.manual_seed(0)
    net, b = Net([16]), batch()
    a = losses(net, b, 0.2)
    dead = ~b["live"]
    changed = {**b, "adv": b["adv"] + 9 * dead, "actions": torch.where(dead, 3, b["actions"])}
    c = losses(net, changed, 0.2)
    for k in ("policy", "entropy", "kl"):
        assert torch.allclose(a[k], c[k])
    moved = losses(net, {**b, "returns": b["returns"] + 9 * dead}, 0.2)
    assert moved["value"] > a["value"] + 1
    # 배울 스텝이 하나도 없어도 값이 깨지지 않는다
    none = losses(net, {**b, "live": torch.zeros(40, dtype=torch.bool)}, 0.2)
    assert all(torch.isfinite(v) for v in none.values()) and none["policy"] == 0


def test_policy_does_not_see_the_present():
    net, obs = Net([16]), torch.randn(5, train.DUEL_FULL)
    other = obs.clone()
    other[:, train.DUEL_OBS :] = 0
    assert torch.equal(net.logits(obs), net.logits(other))
    assert not torch.equal(net.value(obs), net.value(other))


def test_pool_keeps_an_even_spread_and_the_guests():
    guest = Net([8]).state_dict()
    pool = Pool([{"net": guest}], 5, "cpu")
    for i in range(21):
        pool.add(i, Net([8]).state_dict())
    steps = [s for s, _ in pool.old]
    assert len(steps) == 5 and steps[0] == 0 and steps[-1] == 20
    assert max(np.diff(steps)) <= 10
    for seed in range(20):
        pool.draw(train.random.Random(seed))
        same = [torch.equal(w.T, guest["pi.0.weight"]) for w in pool.layers[0][0]]
        assert sum(same) == 2  # 네 묶음 중 둘은 늘 손님


def test_old_models_answer_for_their_own_rows():
    nets = [Net([8, 8]) for _ in range(train.GROUPS)]
    pool = Pool([], 9, "cpu")
    for i, net in enumerate(nets):
        pool.add(i, net.state_dict())
    pool.draw(train.random.Random(3))
    assert sorted(pool.chosen) == [0, 1, 2, 3]
    chosen = [nets[k] for k in pool.chosen]
    obs = torch.randn(4 * 5, train.DUEL_FULL)
    want = [net.logits(x) for net, x in zip(chosen, obs.chunk(4), strict=True)]
    assert torch.allclose(pool.logits(obs), torch.stack(want), atol=1e-6)
    assert pool.act(obs).shape == (20,)


def test_tally_reads_the_winner_from_the_learner():
    seats = Seats(12, [1, 1, 1])
    tally = Tally(seats)
    end = {"foe": None, "varied": False, "frames": 600, "timeout": False}
    for env in range(4, 8):
        tally.add({**end, "env": env, "winner": int(seats.learner[env])})
    tally.add({**end, "env": 0, "winner": 1, "foe": "Mix"})
    tally.add({**end, "env": 0, "winner": 0, "foe": "Mix", "varied": True})
    tally.add({**end, "env": 9, "winner": 2, "timeout": True})
    m = tally.means()
    assert m["win/past"] == 1 and m["win/bot_Mix"] == 0 == m["win/bots_min"]
    assert m["self/timeout"] == 1 and m["self/seat0"] == 0.5 and m["timeout/bots"] == 0


def test_rollout_carries_the_last_state_over():
    d = Rollout(3, 2, "cpu")
    d.obs[-1], d.live[-1] = 5.0, True
    d.start()
    assert (d.obs[0] == 5).all() and d.live[0].all()


def test_learns_against_bots_and_logs():
    t = start(f"base --share 0 0 1 --steps 150000 {SMALL}")
    t.run()
    m = t.tally.means()
    assert m["win/bot_Mix"] > 0.85 and m["win/bots_min"] > 0.7
    assert t.steps >= 150_000 and t.steps % (64 * 32) == 0
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log = EventAccumulator(str(t.dir / "tb"))
    log.Reload()
    tags = set(log.Tags()["scalars"])
    want = {"win/bot_Mix", "timeout/bots", "act/guard", "train/entropy", "train/kl"}
    assert want | {"train/explained_variance", "time/steps_per_second", "train/live"} <= tags


def test_self_play_grows_the_pool_and_beats_it():
    t = start(f"main --steps 250000 --snap-every 60000 {SMALL}")
    t.run()
    assert [s > 0 for s, _ in t.pool.old] == [False, True, True, True, True]
    assert len(list((t.dir / "snaps").glob("*.pt"))) == 5
    # 예전의 나도 함께 늘어 승률로는 알기 어렵다. 정답을 고르는지 본다
    obs = torch.eye(12, train.DUEL_FULL)
    assert t.net.logits(obs).softmax(-1).diagonal().mean() > 0.8
    assert t.tally.means()["win/past"] > 0.5


def test_hunter_only_meets_its_target(runs):
    old = start(f"old --steps 1 {SMALL}")
    target = runs / "old" / "last.pt"
    t = start(f"hunt --hunt {target} --steps 150000 --snap-every 30000 {SMALL}")
    assert len(t.mine) == 64 and t.seats.bots == 0
    t.run()
    assert t.tally.means()["win/past"] > 0.85
    assert t.pool.old == [] and not list((t.dir / "snaps").iterdir())
    for weight in t.pool.layers[0][0]:
        assert torch.equal(weight.T, old.net.pi[0].weight)


def first_layer(path) -> torch.Tensor:
    return load(path)["net"]["pi.0.weight"]


def test_opponents_stay_when_their_files_change(runs, monkeypatch):
    start(f"old --steps 1 {SMALL}")
    last = runs / "old" / "last.pt"
    before = first_layer(last)
    start(f"hunt --hunt {last} --steps 9000 {SMALL}")
    start(f"main --guests {last} --steps 9000 {SMALL}")
    start(f"new --seed 5 --steps 1 {SMALL}")
    last.write_bytes((runs / "new" / "last.pt").read_bytes())
    assert not torch.equal(first_layer(last), before)

    hunter = start("hunt --resume")
    for weight in hunter.pool.layers[0][0]:
        assert torch.equal(weight.T, before)
    met = []

    def play(a, b, late_b=16, shift=0):
        met.append(b)
        return {"wins": 1, "draws": 0, "losses": 1, "timeouts": 0, "seat_rates": [0.5, 0.5]}

    monkeypatch.setattr(evaluate, "player", lambda rounds: play)
    hunter.evaluate()
    kept = runs / "hunt" / "foes" / "00.pt"
    assert met[0] == read(kept) != read(last) and load(kept)["from"] == str(last)
    with pytest.raises(SystemExit):
        start(f"hunt --resume --hunt {last}")

    def guests(t: Trainer) -> list[torch.Tensor]:
        return [g["pi.0.weight"] for g in t.pool.guests]

    again = start("main --resume")
    assert again.args.guests == [str(last)] and torch.equal(guests(again)[0], before)
    # 다시 주면 바꾸고, 그 뒤에는 바꾼 것을 쓴다
    start(f"main --resume --guests {last} {runs / 'hunt' / 'last.pt'}")
    again = start("main --resume")
    assert len(guests(again)) == 2 and torch.equal(guests(again)[0], first_layer(last))


def test_opponents_from_other_rules_are_reported(runs, capsys):
    start(f"old --steps 1 {SMALL}", rules=6)
    last = runs / "old" / "last.pt"
    assert start(f"a --guests {last} --steps 1 {SMALL}").other_rules == [str(last)]
    assert "다른 규칙" in capsys.readouterr().out
    assert start(f"b --guests {last} --steps 1 {SMALL}", rules=6).other_rules == []
    assert "다른 규칙" not in capsys.readouterr().out


def test_settings_that_cannot_work_are_refused():
    for text in ("x --late 20 20", "x --late 0 12", "x --hunt a.pt --guests b.pt"):
        with pytest.raises(SystemExit):
            train.read_args(text.split())
    assert train.read_args(["x", "--late", "12", "20"]).late == [12, 20]


def test_seeds_do_not_share_matches():
    used = []

    class Sim(FakeSim):
        def __init__(self, num_envs, seed=0, **more):
            used.append(range(seed, seed + num_envs))
            super().__init__(num_envs, seed, **more)

    for seed in (0, 1, 2):
        args = train.read_args(f"s{seed} --seed {seed} --steps 1 {SMALL}".split())
        Trainer(args, Sim, 7)
    # 이어 하면 지금까지의 스텝을 더한다. 3억을 넘기지 않는다
    spans = [(r.start, r.stop + 300_000_000) for r in used]
    spans.append((evaluate.EVAL_SEED, evaluate.EVAL_SEED + 1_000_000))
    spans.sort()
    assert all(a[1] < b[0] for a, b in itertools.pairwise(spans))


def test_stops_and_resumes(runs):
    t = start(f"main --steps 40000 --snap-every 10000 {SMALL}")
    t.stopping = True
    t.run()
    assert t.steps == 0
    t.stopping = False
    step = t.collect

    def once():
        step()
        t.stopping = t.steps > 15_000

    t.collect = once
    t.run()
    assert 15_000 < t.steps < 40_000

    again = start("main --resume --steps 50000")
    assert (again.steps, again.rollouts) == (t.steps, t.rollouts)
    assert [s for s, _ in again.pool.old] == [s for s, _ in t.pool.old]
    assert again.args.hidden == [32] and again.args.steps == 50_000
    for a, b in zip(again.net.parameters(), t.net.parameters(), strict=True):
        assert torch.equal(a, b)
    first = next(iter(t.opt.state_dict()["state"].values()))
    assert torch.equal(first["exp_avg"], again.opt.state_dict()["state"][0]["exp_avg"])
    again.run()
    assert again.steps >= 50_000
    config = json.loads((runs / "main" / "config.json").read_text())
    assert len(config["history"]) == 2 and config["history"][0]["args"]["steps"] == 40_000
    assert {"commit", "changes"} <= config["sim"].keys()

    with pytest.raises(ValueError):
        start("main --resume", rules=8)
    with pytest.raises(SystemExit):
        start("main")
    with pytest.raises(SystemExit):
        start("nothing --resume")


def test_init_starts_from_another_model(runs):
    old = start(f"old --steps 1 {SMALL}")
    new = start(f"new --init {runs / 'old' / 'last.pt'} --steps 9999 {SMALL}", rules=8)
    assert new.steps == 0 and torch.equal(new.net.pi[0].weight, old.net.pi[0].weight)


def test_periodic_evaluation_is_written(runs, monkeypatch):
    def play(a, b, late_b=16, shift=0):
        assert isinstance(a, bytes) and a[:4] == b"DUE1"
        r = {"wins": 8, "draws": 0, "losses": 2, "timeouts": 0, "seat_rates": [0.8, 0.8]}
        return r

    monkeypatch.setattr(evaluate, "player", lambda rounds: play)
    start(f"main --steps 9000 {SMALL} --eval-every 4000").run()
    lines = [json.loads(x) for x in (runs / "main" / "eval.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["rows"][0]["name"] == "Mix 늦음 20"
    start(f"hunt --hunt {runs / 'main' / 'last.pt'} --steps 3000 {SMALL} --eval-every 2000").run()
    assert "노린 AI" in (runs / "hunt" / "eval.jsonl").read_text()


def test_bots_that_beat_us_come_more_often():
    rates = {name: 1.0 for name, *_ in train.FOES} | {"Jump": 0.2}
    parts = {name: part for name, _, _, part in train.harder(rates)}
    assert sum(parts.values()) == pytest.approx(1)
    assert parts["Jump"] > 0.5
    assert min(parts.values()) > 0.02
    even = train.harder({name: 1.0 for name, *_ in train.FOES})
    assert all(part > 0 for *_, part in even)


def test_models_that_beat_us_come_more_often():
    pool = Pool([], 9, "cpu")
    for i in range(9):
        pool.add(i, Net([8]).state_dict())
        pool.won[i].extend([i != 4] * 50)
    met = []
    for seed in range(200):
        pool.draw(train.random.Random(seed))
        met += pool.chosen
    counts = [met.count(i) for i in range(9)]
    assert counts[4] == max(counts) > 150 and min(counts) > 20


def test_wins_are_credited_to_the_model_in_that_group():
    seats = Seats(16, [0.5, 0.5, 0])
    pool = Pool([], 9, "cpu")
    for i in range(4):
        pool.add(i, Net([8]).state_dict())
    pool.draw(train.random.Random(0))
    tally = Tally(seats, pool)
    for env in range(seats.past):
        won = env // 2 == 2  # 셋째 묶음에게만 이긴다
        winner = int(seats.learner[env]) if won else 1 - int(seats.learner[env])
        e = {"env": env, "winner": winner, "varied": False, "timeout": False, "frames": 60}
        tally.add(e)
    assert [sum(pool.won[k]) for k in pool.chosen] == [0, 0, 2, 0]


def test_simple_ways_take_their_own_rows_and_get_better():
    seats = Seats(40, [0.3, 0.2, 0.2, 0.3])
    assert seats.rules == 12 and len(seats.rule_rows) == 12
    rows = np.concatenate([seats.mine, seats.rule_rows, seats.old_rows, 2 * np.arange(8) + 1])
    assert sorted(rows) == list(range(80))
    breed = tables.Breed(300, 0)
    for _ in range(25):
        good = (breed.genes == 3).mean(1)
        for i, g in enumerate(good):
            for _ in range(4):
                breed.add(i, g)
        breed.breed()
    assert np.sort((breed.genes == 3).mean(1))[-50:].mean() > 0.7


def test_training_against_simple_ways():
    t = start(f"rules --share 0.4 0.2 0.2 0.2 --steps 30000 --breed-every 2 {SMALL}")
    before = t.rule_foes.genes.copy()
    t.run()
    assert (t.rule_foes.genes != before).any()
    assert "win/rules" in t.tally.means()


def test_a_table_reads_the_screen():
    genes = np.zeros((3, tables.GENES), int)
    genes[:, 1 * len(tables.FOE) + 2] = 9  # 250 안에서 강공격이 보이면 뒤로 대시
    genes[:, tables.WAKE] = 4
    obs = np.zeros((3, train.DUEL_FULL), np.float32)
    obs[:, [7, tables.SIDE + 7]] = 1
    obs[:, 2 * tables.SIDE] = 0.2
    obs[:, tables.SIDE + 11] = 1
    obs[1, [20, 21]] = 0.5
    obs[2, 25] = 0.5
    assert tables.moves(genes, obs).tolist() == [9, 4, tables.ATTACK]


def test_known_tables_that_win_sit_more_often():
    known = np.arange(4)[:, None].repeat(tables.GENES, 1)
    breed = tables.Breed(90, 0, known)
    for _ in range(8):
        for i in range(60):
            for _ in range(4):
                breed.add(i, float(breed.who[i] == 2))
        breed.breed()
    assert np.array_equal(breed.genes[:60], known[breed.who])
    assert (breed.who == 2).mean() > 0.6 and len(np.unique(breed.who)) > 1
