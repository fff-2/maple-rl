"""진짜 시뮬레이터와 맞는지. 대전용 maple_sim을 PYTHONPATH로 줄 때만 돈다."""

import numpy as np
import pytest
import torch

from duel import evaluate, export, train
from duel.export import DUEL_OBS, constant, pack
from duel.train import FOES, Net

maple_sim = pytest.importorskip("maple_sim")
if not hasattr(maple_sim, "DuelVecSim"):
    pytest.skip("대전이 없는 maple_sim이다", allow_module_level=True)


def strong_net() -> tuple[Net, bytes]:
    torch.manual_seed(0)
    net = Net([256, 256])
    # 막 만든 망은 확률이 모두 비슷해 시험이 되지 않는다
    net.pi[-1].weight.data *= 300
    return net, pack([{"net": net.state_dict(), "rules": maple_sim.duel_rules(), "late": 16}])


def test_rust_and_torch_agree():
    net, data = strong_net()
    obs = (torch.rand(300, DUEL_OBS) * 2 - 1).float()
    want = net.pi(obs).softmax(-1).detach().numpy()
    assert np.ptp(want) > 0.5
    assert np.abs(maple_sim.duel_probs(data, obs.numpy()) - want).max() < 1e-3


def test_every_name_in_the_table_exists():
    data = strong_net()[1]
    rows = evaluate.table(evaluate.player(4), data, {"예전": data}, {"사냥꾼": data})
    assert len(rows) == 26
    assert {name for name, *_ in FOES} == set(maple_sim.DUEL_BOTS)
    r = maple_sim.duel_eval(constant(0), "Random", 4)
    assert r["actions_a"][0] == pytest.approx(1)


def test_training_runs_on_the_simulator(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RUNS", tmp_path)
    torch.set_num_threads(1)
    text = "real --device cpu --envs 40 --rollout 256 --hidden 32 --batch 2048 --steps 40000 "
    text += "--eval-every 30000 --eval-rounds 4 --threads 2 --log-every 1"
    t = train.Trainer(train.read_args(text.split()), maple_sim.DuelVecSim, maple_sim.duel_rules())
    t.run()
    assert "self/seconds" in t.tally.means()
    assert np.isfinite(list(t.update().values())).all()
    assert (t.dir / "eval.jsonl").exists()


def real_obs(net: Net) -> torch.Tensor:
    """두 자리를 `net`이 맡아 싸울 때 정책이 보는 관측"""
    sim = maple_sim.DuelVecSim(16, seed=1, threads=2)
    obs, seen = sim.reset_batch()[0], []
    for _ in range(200):
        seen.append(torch.from_numpy(obs[:, :DUEL_OBS]))
        obs = sim.step_batch(train.pick(net.pi(seen[-1])).numpy())[0]
    return torch.cat(seen)


@torch.no_grad()
def test_exported_training_matches_torch(tmp_path, monkeypatch):
    """학습이 저장한 모델을 명령으로 뽑은 파일을, 실제 전투의 관측에서 견준다."""
    monkeypatch.setattr(train, "RUNS", tmp_path)
    text = "real --device cpu --share 0 0 1 --envs 64 --rollout 128 --batch 1024 --lr 3e-3 3e-3 "
    text += "--max-kl 1 --entropy 0 0 --steps 60000 --eval-every 0 --threads 2"
    t = train.Trainer(train.read_args(text.split()), maple_sim.DuelVecSim, maple_sim.duel_rules())
    with torch.enable_grad():
        t.run()
    out = tmp_path / "duel.bin"
    monkeypatch.setattr("sys.argv", ["export", str(t.dir / "last.pt"), "--out", str(out)])
    export.main()
    net = Net([256, 256])
    net.load_state_dict(export.load(t.dir / "last.pt")["net"])
    obs = real_obs(net)
    want = net.pi(obs).softmax(-1).numpy()
    # 고르게 뽑는 망이면 시험이 되지 않는다
    assert want.max() > 0.5
    assert np.abs(maple_sim.duel_probs(out.read_bytes(), obs.numpy()) - want).max() < 1e-3
