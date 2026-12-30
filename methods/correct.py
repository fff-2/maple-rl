"""길잡이의 행동을 뚜렷이 나을 때만 고치는 신경망을 가르친다.

1. 고친 정책으로 여러 전투를 진행하며 장면을 고른다.
2. 장면마다 할 수 있는 행동을 하나씩 해 보고 `--depth`스텝을 길잡이대로 싸운 뒤, 멈춘 곳의 가치를 가치망으로 더한다.
   길잡이의 행동보다 나은 점수(이득)를 `--clip`에서 자른다. 드문 승패가 배우는 양을 독차지하지 않게 한다.
3. 신경망이 화면만 보고 행동마다 이득을 맞히게 한다. 정책의 확률을 직접 고치면 거의 고르지 않던 행동을 못 배운다.
4. 싸울 때는 예측한 이득이 문턱보다 큰 행동이 있으면 그것을, 아니면 길잡이의 행동을 한다.

고친 정책을 신경망 하나로 옮기려면 `grow.py`처럼 증류한다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from torch import nn

from core.gym_wrapper import SimVecEnv
from evaluate import EVAL_SEED, evaluate, show
from methods.expert import shape_of, take_over
from tools.export_actor import pack
from tools.grow import heads

ROOT = Path(__file__).resolve().parents[1]
ZOOMS = (10.0, 40.0)


class Guide:
    """모델 하나, 또는 행동 확률을 평균 낸 여러 모델. 가치는 게임의 점수 단위로 돌려준다."""

    def __init__(self, files: list[str], env, device) -> None:
        self.policies, self.scales = [], []
        for file in files:
            model = MaskablePPO("MlpPolicy", env, policy_kwargs=shape_of(file), device=device)
            take_over(model.policy, MaskablePPO.load(file, device=device).policy)
            model.policy.set_training_mode(False)
            self.policies.append(model.policy)
            scale = json.loads(Path(file).with_name("scale.json").read_text())
            self.scales.append(float(np.sqrt(scale["var"])))
        self.device = self.policies[0].device

    def usual(self, obs, mask) -> torch.Tensor:
        probs = [heads(p, obs, mask)[0].softmax(-1) for p in self.policies]
        return torch.stack(probs).mean(0).argmax(1)

    def value(self, obs) -> torch.Tensor:
        pairs = zip(self.policies, self.scales, strict=True)
        return torch.stack([p.predict_values(obs)[:, 0] * s for p, s in pairs]).mean(0)


class Corrector(nn.Module):
    """행동마다 길잡이보다 몇 점 나을지 맞힌다. 가까운 거리의 차이가 보이도록 0 근처를 확대해 함께 본다."""

    def __init__(self, size: int, actions: int, width: int = 512, layers: int = 2) -> None:
        super().__init__()
        parts, last = [], size * (1 + len(ZOOMS))
        for _ in range(layers):
            parts += [nn.Linear(last, width), nn.LayerNorm(width), nn.GELU()]
            last = width
        self.net = nn.Sequential(*parts, nn.Linear(last, actions))

    def forward(self, obs):
        return self.net(torch.cat([obs, *(torch.tanh(z * obs) for z in ZOOMS)], -1))


def corrected(guide, net, margin: float):
    """(전투, 관측, 마스크)를 받아 행동을 고르는 함수"""

    def act(_, obs, mask):
        o = torch.as_tensor(obs, device=guide.device)
        m = torch.as_tensor(mask, device=guide.device)
        with torch.no_grad():
            usual = guide.usual(o, m)
            gain = net(o).masked_fill(~m, -torch.inf)
            gain[torch.arange(len(o)), usual] = 0.0
            best, action = gain.max(1)
        return torch.where(best > margin, action, usual).cpu().numpy()

    return act


def look(sim, guide, file: bytes, obs, mask, picked, depth: int, samples: int, gamma: float, seed):
    """(길잡이의 행동, 행동마다 그보다 나은 점수). 쓸 수 없는 행동은 0이다."""
    scores, at, ends = sim.look_ahead_ends(file, picked, depth, samples, seed)
    scores = torch.as_tensor(scores, device=guide.device)
    m = torch.as_tensor(mask[picked], device=guide.device)
    with torch.no_grad():
        usual = guide.usual(torch.as_tensor(obs[picked], device=guide.device), m)
        if len(at):
            i, a = torch.as_tensor(at, device=guide.device).T
            later = guide.value(torch.as_tensor(ends, device=guide.device))
            scores.index_put_((i, a), later * gamma**depth / samples, accumulate=True)
    gain = scores - scores.gather(1, usual[:, None])
    return usual, torch.where(m, gain, 0.0)


class Scenes:
    """모은 장면. 가득 차면 오래된 것부터 덮어쓴다."""

    def __init__(self, room: int, size: int, actions: int, device) -> None:
        self.obs = torch.zeros(room, size, dtype=torch.float16, device=device)
        self.mask = torch.zeros(room, actions, dtype=torch.bool, device=device)
        self.gain = torch.zeros(room, actions, dtype=torch.float16, device=device)
        self.added = 0

    def __len__(self) -> int:
        return min(self.added, len(self.obs))

    def add(self, *rows) -> None:
        at = torch.arange(self.added, self.added + len(rows[0]), device=self.obs.device)
        for mine, new in zip((self.obs, self.mask, self.gain), rows, strict=True):
            mine[at % len(mine)] = torch.as_tensor(new, device=mine.device).to(mine.dtype)
        self.added += len(at)

    def save(self, path: Path) -> None:
        n = len(self)
        rows = {"obs": self.obs, "mask": self.mask, "gain": self.gain}
        torch.save({k: v[:n].cpu().clone() for k, v in rows.items()}, path)


def learn(net, opt, scenes, updates: int, batch: int, clip: float) -> float:
    losses = []
    for _ in range(updates):
        i = torch.randint(len(scenes), (batch,), device=scenes.obs.device)
        m = scenes.mask[i]
        wrong = net(scenes.obs[i].float()) - scenes.gain[i].float().clamp(-clip, clip)
        loss = (wrong.square() * m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
    return torch.stack(losses).mean().item()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument(
        "--guide", nargs="+", required=True, help="모델 zip. 옆에 scale.json이 있어야 한다"
    )
    p.add_argument("--damage-mult", type=float, default=3.0)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--rollout", type=int, default=64, help="한 묶음에 진행하는 스텝 수")
    p.add_argument("--per-step", type=int, default=256, help="스텝마다 점수를 잴 전투 수")
    p.add_argument("--depth", type=int, default=45, help="내다보는 스텝 수. 15가 1초")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--gamma", type=float, default=0.999, help="길잡이가 배운 할인율")
    p.add_argument("--clip", type=float, default=3.0)
    p.add_argument("--margin", type=float, default=0.4, help="모을 때 쓰는 문턱")
    p.add_argument("--margins", type=float, nargs="+", default=[0.2, 0.4, 0.8], help="평가할 문턱")
    p.add_argument("--explore", type=float, default=0.03, help="모을 때 아무 행동이나 할 비율")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--room", type=int, default=3_000_000)
    p.add_argument("--reuse", type=float, default=6.0, help="장면 하나를 배우는 평균 횟수")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--skull-lost", type=float, default=-16.0)
    p.add_argument("--late-start", type=float, nargs=2, default=(0.5, 0.1))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--eval-episodes", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))
    env = SimVecEnv(
        args.n_envs,
        seed=args.seed * 100_000_000 + 80_000_000,
        damage_mult=args.damage_mult,
        gamma=args.gamma,
        skull_lost=args.skull_lost,
        late_start=tuple(args.late_start),
        threads=args.threads,
    )
    size, actions = env.observation_space.shape[0], env.action_space.n
    guide = Guide(args.guide, env, args.device)
    file = pack(guide.policies, "basic", args.damage_mult)
    net = Corrector(size, actions, args.width, args.layers).to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    scenes = Scenes(args.room, size, actions, args.device)
    rng = np.random.default_rng(args.seed)
    act = corrected(guide, net, args.margin)

    def test(r: int) -> None:
        # 배우기 전에는 문턱과 상관없이 길잡이와 같아야 한다
        for margin in args.margins if r else [torch.inf]:
            result = evaluate(
                corrected(guide, net, margin),
                episodes=args.eval_episodes,
                seed=EVAL_SEED,
                damage_mult=args.damage_mult,
            )
            show(f"{r:4d}번째 문턱 {margin}", result)
            row = {"round": r, "margin": margin if r else None, "scenes": scenes.added, **result}
            with (run / "eval.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
        torch.save(net.state_dict(), run / "net.pt")

    test(0)
    env.reset()
    obs, mask = env.sim.reset_batch(None)
    start = time.perf_counter()
    for r in range(1, args.rounds + 1):
        got, had = [], scenes.added
        for t in range(args.rollout):
            free = np.flatnonzero(mask.sum(1) > 1)
            picked = rng.choice(free, min(args.per_step, len(free)), replace=False)
            seed = (r << 52) + (t << 40)
            usual, gain = look(
                env.sim, guide, file, obs, mask, picked, args.depth, args.samples, args.gamma, seed
            )
            action = act(env.sim, obs, mask)
            # 아직 배우지 않은 장면이라, 지금 고르는 행동이 정말 나은지 여기서 잰다
            mine = torch.as_tensor(action[picked], device=args.device)
            real = gain.clamp(-args.clip, args.clip).gather(1, mine[:, None])[:, 0]
            got.append(torch.stack([real.mean(), (mine != usual).float().mean()]))
            scenes.add(obs[picked], mask[picked], gain)
            wild = np.flatnonzero(rng.random(len(action)) < args.explore)
            action[wild] = np.where(mask[wild], rng.random(mask[wild].shape), -1.0).argmax(1)
            obs, _, _, mask, _ = env.sim.step_batch(action.astype(np.int64))
        for g in opt.param_groups:
            g["lr"] = args.lr * (1.0 - 0.9 * r / args.rounds)
        updates = max(1, round((scenes.added - had) * args.reuse / args.batch_size))
        loss = learn(net, opt, scenes, updates, args.batch_size, args.clip)
        real, differs = torch.stack(got).mean(0).tolist()
        print(
            f"{r:4d} {(time.perf_counter() - start) / 60:4.0f}분  장면 {scenes.added:,}"
            f"  새 장면에서 길잡이보다 {real:+.4f}점 (다르게 한 비율 {differs:.1%})  오차 {loss:.3f}",
            flush=True,
        )
        if r % args.eval_every == 0 or r == args.rounds:
            test(r)
    scenes.save(run / "scenes.pt")


if __name__ == "__main__":
    main()
