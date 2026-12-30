import json
import sys

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from core.networks import policy_kwargs
from methods import correct
from tools.export_actor import pack


def make_guide(folder, seeds=(1,)):
    env = SimVecEnv(8, seed=1, damage_mult=3.0)
    files = []
    for seed in seeds:
        here = folder / str(seed)
        here.mkdir()
        kw = {"policy_kwargs": policy_kwargs([8]), "device": "cpu", "seed": seed}
        MaskablePPO("MlpPolicy", env, **kw).save(here / "best.zip")
        (here / "scale.json").write_text(json.dumps({"mean": 0.0, "var": 4.0, "count": 1.0}))
        files.append(str(here / "best.zip"))
    return env, files


def test_the_guide_is_changed_only_above_the_margin(tmp_path):
    env, files = make_guide(tmp_path)
    guide = correct.Guide(files, env, "cpu")
    obs, mask = env.sim.reset_batch(0)
    usual = guide.usual(torch.as_tensor(obs), torch.as_tensor(mask)).numpy()
    other = np.array([np.flatnonzero(m)[np.flatnonzero(m) != u][0] for m, u in zip(mask, usual)])

    def net(o):
        gain = torch.full(
            (len(o), maple_sim.NUM_ACTIONS), 9.0
        )  # 막힌 행동이 가장 좋아 보여도 고르지 않는다
        gain[torch.as_tensor(mask)] = -1.0
        gain[torch.arange(len(o)), torch.as_tensor(other)] = 0.5
        return gain

    assert np.array_equal(correct.corrected(guide, net, 0.4)(None, obs, mask), other)
    assert np.array_equal(correct.corrected(guide, net, 0.6)(None, obs, mask), usual)


def test_the_value_after_the_last_step_is_added(tmp_path):
    env, files = make_guide(tmp_path, (1, 2))
    guide = correct.Guide(files, env, "cpu")
    file = pack(guide.policies, "basic", 3.0)
    obs, mask = env.sim.reset_batch(0)
    picked = np.array([5, 2])
    usual, gain = correct.look(env.sim, guide, file, obs, mask, picked, 10, 1, 0.999, 7)
    scores, at, ends = env.sim.look_ahead_ends(file, picked, 10, 1, 7)
    assert len(at) == mask[picked].sum()  # 10스텝 안에는 전투가 끝나지 않는다
    with torch.no_grad():
        later = guide.value(torch.as_tensor(ends)).numpy()
        one = [p.predict_values(torch.as_tensor(ends))[:, 0].numpy() * 2.0 for p in guide.policies]
    assert np.allclose(later, np.mean(one, 0), atol=1e-5)
    for (i, a), v in zip(at, later, strict=True):
        scores[i, a] += 0.999**10 * v
    want = scores - scores[[0, 1], usual.numpy()][:, None]
    assert np.allclose(gain.numpy(), np.where(mask[picked], want, 0.0), atol=1e-4)


def test_gains_are_learned():
    torch.manual_seed(0)
    scenes = correct.Scenes(2000, 6, 4, "cpu")
    obs = torch.rand(3000, 6) * 2 - 1
    gain = torch.stack([obs[:, 0], -obs[:, 0], 50 * obs[:, 1], torch.zeros(3000)], 1)
    for i in torch.arange(3000).split(1000):
        scenes.add(obs[i], torch.ones(1000, 4, dtype=torch.bool), gain[i])
    assert len(scenes) == 2000 and torch.allclose(scenes.obs[0].float(), obs[2000], atol=1e-3)
    net = correct.Corrector(6, 4, 64)
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    first = correct.learn(net, opt, scenes, 1, 256, 3.0)
    correct.learn(net, opt, scenes, 400, 256, 3.0)
    last = correct.learn(net, opt, scenes, 50, 256, 3.0)
    assert last < 0.05 and first > 0.5


def test_it_runs_and_saves(tmp_path, monkeypatch):
    _, files = make_guide(tmp_path)
    monkeypatch.setattr(correct, "ROOT", tmp_path)
    small = "--name x --rounds 2 --n-envs 16 --rollout 4 --per-step 8 --depth 5 --eval-every 1"
    small += " --eval-episodes 4 --margins 0.4 --room 100 --width 16 --threads 2 --device cpu"
    monkeypatch.setattr(sys, "argv", ["correct.py", "--guide", *files, *small.split()])
    correct.main()
    rows = [json.loads(x) for x in (tmp_path / "runs/x/eval.jsonl").read_text().splitlines()]
    assert [r["round"] for r in rows] == [0, 1, 2]
    # 고를 행동이 없는 전투는 건너뛰므로 2번 x 4스텝 x 8개보다 조금 적을 수 있다
    saved = len(torch.load(tmp_path / "runs/x/scenes.pt")["obs"])
    assert 48 <= saved == rows[-1]["scenes"] <= 64
