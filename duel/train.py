"""대전 AI 학습. 두 자리를 함께 배우는 PPO 한 파일.

상대는 지금의 나, 예전의 나, 봇이다. 스텝은 배우는 쪽의 판단 수다.
사용법:
    python -m duel.train base --share 0 0 1 --steps 1e7      # 봇만 상대로 (기준선)
    python -m duel.train main --steps 1e8                    # 셀프 플레이
    python -m duel.train hunt --hunt runs/duel/main/last.pt --steps 2.5e7   # 사냥꾼
    python -m duel.train main --resume                       # 멈춘 곳부터
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import signal
import subprocess
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from duel import evaluate, tables
from duel.export import DUEL_ACTS, DUEL_OBS, layers, load, pack
from duel.memory import MARK, Recurrent, beside, gru_step

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "duel"
# 뒤쪽 63칸은 늦지 않은 상태라 가치망만 본다
DUEL_FULL = 238
# 상대의 버릇을 센 칸
HABITS = slice(154, 175)
ACTIONS = ["still", "front", "back", "crouch", "guard", "jump", "jump_front", "jump_back"]
ACTIONS += ["dash_front", "dash_back", "attack", "heavy"]
# 예전의 나를 한 번에 올리는 수
GROUPS = 4
OTHER_BOTS = [*evaluate.STYLES, "Tap", "Random"]
FOES = [("Mix", 14, 24, 0.3)] + [(b, 14, 24, 0.7 / len(OTHER_BOTS)) for b in OTHER_BOTS]


def mlp(sizes: list[int], last: float) -> nn.Sequential:
    out: list[nn.Module] = []
    for i, (a, b) in enumerate(itertools.pairwise(sizes)):
        end = i + 2 == len(sizes)
        layer = nn.Linear(a, b)
        nn.init.orthogonal_(layer.weight, last if end else 2**0.5)
        nn.init.zeros_(layer.bias)
        out += [layer] if end else [layer, nn.Tanh()]
    return nn.Sequential(*out)


class Net(nn.Module):
    """`gru`가 0이면 기억이 없는 망이다. 기억이 있으면 관측은 [스텝, 행, 칸]이다."""

    def __init__(self, hidden: list[int], gru: int = 0, skip: bool = False) -> None:
        super().__init__()
        self.gru, self.skip = gru, skip
        self.pi = self.part(DUEL_OBS, hidden, DUEL_ACTS, 0.01)
        self.v = self.part(DUEL_FULL, hidden, 1, 1.0)

    def part(self, inputs: int, hidden: list[int], outputs: int, last: float) -> nn.Module:
        if not self.gru:
            return mlp([inputs, *hidden, outputs], last)
        front = nn.Sequential(*mlp([inputs, *hidden], 2**0.5), nn.Tanh())
        wide = self.gru + (hidden[-1] if self.skip else 0)
        return Recurrent(front, hidden[-1], self.gru, mlp([wide, outputs], last))

    def logits(self, obs: torch.Tensor, h=None, fresh=None) -> torch.Tensor:
        seen = obs[..., :DUEL_OBS]
        return self.pi(seen, h, fresh)[0] if self.gru else self.pi(seen)

    def value(self, obs: torch.Tensor, h=None, fresh=None) -> torch.Tensor:
        return (self.v(obs, h, fresh)[0] if self.gru else self.v(obs)).squeeze(-1)

    def step(self, obs: torch.Tensor, h=None, fresh=None) -> tuple[torch.Tensor, torch.Tensor]:
        """한 스텝의 로짓과 다음 기억"""
        if not self.gru:
            return self.logits(obs), h
        out, h = self.pi(obs[None, :, :DUEL_OBS], h, None if fresh is None else fresh[None])
        return out[0], h[0]

    def hide_habits(self) -> None:
        """버릇 칸의 가중치를 0에 묶는다. 저장한 모델만으로 어디서나 그 칸을 보지 않는다."""
        for part in (self.pi, self.v):
            weight = (part.front if self.gru else part)[0].weight
            weight.data[:, HABITS] = 0
            seen = torch.ones_like(weight)
            seen[:, HABITS] = 0
            weight.register_hook(lambda g, seen=seen: g * seen)


def player(weights: dict, device) -> Net:
    """저장한 가중치의 모양대로 만든 망. 가치망은 없어도 된다."""
    gru = weights[MARK].shape[0] // 3 if MARK in weights else 0
    hidden = [w.shape[0] for w, _ in layers(weights, "pi.front." if gru else "pi.")]
    skip = bool(gru) and weights["pi.head.0.weight"].shape[1] > gru
    net = Net(hidden if gru else hidden[:-1], gru, skip).to(device)
    lost = net.load_state_dict(weights, strict=False)
    if lost.unexpected_keys or any(k.startswith("pi.") for k in lost.missing_keys):
        raise ValueError(f"모델의 모양이 다르다: {lost}")
    return net


def matches_over(episodes: list[dict]) -> list[int]:
    """경기가 끝난 환경. 여기서만 기억을 지운다."""
    return [e["env"] for e in episodes if e["match_over"]]


def pick(logits: torch.Tensor) -> torch.Tensor:
    """확률대로 뽑는다."""
    noise = -torch.empty_like(logits).exponential_().log()
    return (logits + noise).argmax(-1)


def harder(rates: dict[str, float]) -> list[tuple[str, int, int, float]]:
    """많이 지는 봇을 더 자주 만난다. 반은 원래 비중으로 두어 이기는 봇도 잊지 않는다."""
    lost = [1 - rates.get(name, 0.5) for name, *_ in FOES]
    total = sum(lost) or 1.0
    return [
        (name, low, high, 0.5 * part + 0.5 * x / total)
        for (name, low, high, part), x in zip(FOES, lost, strict=True)
    ]


class Seats:
    """환경을 [봇 | 예전의 나 | 단순한 방법 | 지금의 나]로 나누고, 행마다 누가 맡는지 정한다."""

    def __init__(self, envs: int, share: list[float]) -> None:
        if len(share) not in (3, 4) or min(share) < 0 or sum(share) <= 0:
            raise ValueError("상대의 비율은 셋이나 넷이고, 0 이상이며 하나는 0보다 커야 한다")
        own, past, bots, rules = (s / sum(share) for s in [*share, 0.0][:4])
        self.bots = round(envs * bots)
        self.past = min(round(envs * past / GROUPS), (envs - self.bots) // GROUPS) * GROUPS
        self.rules = min(round(envs * rules), envs - self.bots - self.past)
        if own == 0 and self.bots + self.past + self.rules != envs:
            raise ValueError(f"지금의 나 없이 나누려면 예전의 나가 {GROUPS}의 배수여야 한다")
        ids = np.arange(envs)
        self.in_past = (ids >= self.bots) & (ids < self.bots + self.past)
        end = self.bots + self.past
        self.in_rules = (ids >= end) & (ids < end + self.rules)
        # 배우는 자리. 예전의 나, 단순한 방법과는 자리를 번갈아 맡고, 봇은 늘 1번이다
        self.learner = np.where(self.in_past | self.in_rules, ids % 2, 0)
        foe = 2 * ids + 1 - self.learner
        self.old_rows = foe[self.in_past]
        self.rule_rows = foe[self.in_rules]
        taken = foe[: end + self.rules]
        self.mine = np.setdiff1d(np.arange(2 * envs), taken)


class Pool:
    """예전의 나. 손님(사냥꾼, 다른 학습의 모델)은 빼지 않고 늘 남긴다."""

    def __init__(self, guests: list[dict], limit: int, device) -> None:
        self.limit, self.device = limit, device
        self.guests = [self.policy(g["net"]) for g in guests]
        self.old: list[tuple[int, dict]] = []  # (스텝, 정책망)
        # 상대마다 최근에 이긴 비율. 손님은 음수 번호, 예전의 나는 스텝으로 적는다
        self.won: dict[int, deque[float]] = defaultdict(lambda: deque(maxlen=200))
        self.chosen: list[int] = []
        self.h: torch.Tensor | None = None  # [묶음, 행, 크기]

    def policy(self, net: dict) -> dict:
        kept = {k: v for k, v in net.items() if k.startswith("pi.")}
        return {k: v.detach().to(self.device, copy=True) for k, v in kept.items()}

    def add(self, steps: int, net: dict) -> None:
        self.old.append((steps, self.policy(net)))
        if len(self.old) > self.limit:
            # 이웃과 가장 촘촘한 것을 빼면 처음부터 지금까지 고르게 남는다
            at = [s for s, _ in self.old]
            del self.old[min(range(1, len(at) - 1), key=lambda i: at[i + 1] - at[i - 1])]

    def lost(self, key: int) -> float:
        """자주 지는 상대일수록 크다. 다 이겨도 가끔은 만난다."""
        won = self.won.get(key)
        return 1.05 - (sum(won) / len(won) if won else 0.5)

    def draw(self, rng: random.Random) -> list[int]:
        """다음 몇 롤아웃의 상대를 고른다. 사냥꾼이 찾은 약점을 잊지 않게 반은 늘 손님이다.

        상대가 바뀐 묶음을 돌려준다.
        """
        before = self.chosen or [None] * GROUPS
        guests = {-1 - i: p for i, p in enumerate(self.guests)}
        old = dict(self.old)
        places = [guests, guests, old, old] if guests and old else [guests or old] * GROUPS
        self.chosen = []
        for choices in places:
            fresh = [k for k in choices if k not in self.chosen] or list(choices)
            self.chosen += rng.choices(fresh, [self.lost(k) for k in fresh])
        chosen = [(guests | old)[k] for k in self.chosen]
        # 하나씩 계산하면 모으는 시간의 1/4이 들어 층마다 묶어 둔다
        self.layers = self.stack([layers(n) for n in chosen if MARK not in n])
        grus = [n for n in chosen if MARK in n]
        self.front = self.stack([layers(n, "pi.front.") for n in grus])
        self.head = self.stack([layers(n, "pi.head.") for n in grus])
        self.cell = self.stack([[(n[f"pi.gru.weight_{k}_l0"], n[f"pi.gru.bias_{k}_l0"])
                                 for k in ("ih", "hh")] for n in grus])  # fmt: skip
        self.plain, self.deep = (
            torch.tensor(at, dtype=torch.int64, device=self.device)
            for at in (
                [i for i, n in enumerate(chosen) if MARK not in n],
                [i for i, n in enumerate(chosen) if MARK in n],
            )
        )
        changed = [i for i in range(GROUPS) if before[i] != self.chosen[i]]
        if self.h is not None:
            self.h[changed] = 0
        return changed

    @staticmethod
    def stack(nets: list[list]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (torch.stack([w for w, _ in layer]).mT, torch.stack([b for _, b in layer])[:, None])
            for layer in zip(*nets, strict=True)
        ]

    def act(self, obs: torch.Tensor, fresh: torch.Tensor | None = None) -> torch.Tensor:
        return pick(self.logits(obs, fresh)).flatten()

    def logits(self, obs: torch.Tensor, fresh: torch.Tensor | None = None) -> torch.Tensor:
        """행을 차례로 네 묶음으로 나눠 묶음마다 다른 모델로 계산한다."""
        x = obs[:, :DUEL_OBS].unflatten(0, (GROUPS, -1))
        if not len(self.deep):
            return self.run(self.layers, x)
        out = x.new_empty(*x.shape[:2], DUEL_ACTS)
        if len(self.plain):
            out[self.plain] = self.run(self.layers, x[self.plain])
        if self.h is None:
            self.h = x.new_zeros(*x.shape[:2], self.cell[1][0].shape[1])
        if fresh is not None:
            self.h *= ~fresh.view(GROUPS, -1, 1)
        seen = self.run(self.front, x[self.deep]).tanh()
        h = gru_step(seen, self.h[self.deep], *self.cell[0], *self.cell[1])
        self.h[self.deep] = h
        out[self.deep] = self.run(self.head, beside(seen, h, self.head[0][0].shape[1]))
        return out

    @staticmethod
    def run(stack: list[tuple], x: torch.Tensor) -> torch.Tensor:
        for i, (weight, bias) in enumerate(stack):
            x = torch.baddbmm(bias, x.tanh() if i else x, weight)
        return x


class Tally:
    """정식으로 시작한 최근 라운드의 성적"""

    def __init__(
        self, seats: Seats, pool: Pool | None = None, rules: tables.Breed | None = None, keep=400
    ) -> None:
        self.seats, self.pool, self.rules = seats, pool, rules
        self.recent: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=keep))

    def add(self, e: dict) -> None:
        if e["varied"]:
            return
        env, winner = e["env"], e["winner"]
        timeout = float(e["timeout"])
        if env < self.seats.bots:
            who = f"bot_{e['foe']}"
        elif self.seats.in_past[env]:
            who = "past"
            group = (env - self.seats.bots) * GROUPS // self.seats.past
        elif self.seats.in_rules[env]:
            who = "rules"
        else:
            self.recent["self/seat0"].append(0.5 if winner > 1 else float(winner == 0))
            self.recent["self/timeout"].append(timeout)
            self.recent["self/seconds"].append(e["frames"] / 60)
            return
        won = 0.5 if winner > 1 else float(winner == self.seats.learner[env])
        self.recent[f"win/{who}"].append(won)
        if who == "past" and self.pool:
            self.pool.won[self.pool.chosen[group]].append(won)
        if who == "rules" and self.rules:
            self.rules.add(env - self.seats.bots - self.seats.past, 1 - won)
        self.recent[f"timeout/{'past' if who == 'past' else 'bots'}"].append(timeout)

    def bot_rates(self) -> dict[str, float]:
        head = "win/bot_"
        return {k[len(head) :]: float(np.mean(v)) for k, v in self.recent.items() if head in k}

    def means(self) -> dict[str, float]:
        out = {k: float(np.mean(v)) for k, v in self.recent.items()}
        bots = [v for k, v in out.items() if k.startswith("win/bot_")]
        if bots:
            out |= {"win/bots_mean": float(np.mean(bots)), "win/bots_min": min(bots)}
        return out


class Rollout:
    """배우는 행만 학습 장치에 쌓는다."""

    def __init__(self, steps: int, rows: int, device) -> None:
        def room(*shape: int, dtype=torch.float32) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        # 마지막 상태의 가치도 필요해 한 칸 더 둔다
        self.obs = room(steps + 1, rows, DUEL_FULL)
        self.live = room(steps + 1, rows, dtype=torch.bool)
        # 이 스텝을 읽기 전에 기억을 지우는지
        self.fresh = room(steps + 1, rows, dtype=torch.bool)
        self.actions = room(steps, rows, dtype=torch.int64)
        self.logp, self.rewards, self.dones = (room(steps, rows) for _ in range(3))

    def start(self) -> None:
        for x in (self.obs, self.live, self.fresh):
            x[0] = x[-1].clone()


def advantages(rewards, dones, values, gamma: float, lam: float) -> torch.Tensor:
    """GAE. `values`는 한 칸 더 길다. 라운드의 끝은 늘 진짜 끝이라 뒤를 잇지 않는다."""
    out = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        go = 1.0 - dones[t]
        last = rewards[t] + gamma * values[t + 1] * go - values[t] + gamma * lam * go * last
        out[t] = last
    return out


def losses(net: Net, batch: dict, clip: float) -> dict[str, torch.Tensor]:
    """무엇을 눌러도 같은 스텝(`live`가 거짓)은 가치만 배운다."""
    live = batch["live"].float()
    count = live.sum().clamp(min=1.0)

    def mean(x: torch.Tensor) -> torch.Tensor:
        return (x * live).sum() / count

    fresh = batch.get("fresh")
    value = net.value(batch["obs"], batch.get("v_h"), fresh)
    logp = net.logits(batch["obs"], batch.get("pi_h"), fresh).log_softmax(-1)
    diff = logp.gather(-1, batch["actions"][..., None]).squeeze(-1) - batch["logp"]
    ratio = diff.exp()
    adv = batch["adv"]
    center = mean(adv)
    adv = (adv - center) / (mean((adv - center) ** 2).sqrt() + 1e-8)
    return {
        "policy": -mean(torch.min(adv * ratio, adv * ratio.clamp(1 - clip, 1 + clip))),
        "value": ((value - batch["returns"]) ** 2).mean(),
        "entropy": mean(-(logp.exp() * logp).sum(-1)),
        "kl": mean(ratio - 1 - diff).detach(),
        "clipped": mean(((ratio - 1).abs() > clip).float()).detach(),
    }


def slide(first: float, last: float, part: float) -> float:
    return first + (last - first) * min(max(part, 0.0), 1.0)


def changes(repo: Path) -> dict[str, str]:
    """커밋과, 커밋하지 않은 내용의 해시. 같은 코드로 학습했는지 견준다."""

    def git(*cmd: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(repo), *cmd], check=False, capture_output=True
        ).stdout

    digest = hashlib.sha256(git("diff", "HEAD"))
    for name in sorted(git("ls-files", "-oz", "--exclude-standard").split(b"\0")):
        path = repo / name.decode()
        if name and path.is_file():
            digest.update(name + path.read_bytes())
    commit = git("describe", "--always", "--dirty").decode().strip()
    return {"commit": commit, "changes": digest.hexdigest()[:16]}


class Trainer:
    def __init__(self, args: argparse.Namespace, sim_type, rules: int) -> None:
        self.args, self.rules = args, rules
        self.dir = RUNS / args.name
        self.device = torch.device(args.device)
        self.steps = self.rollouts = 0
        self.stopping = False
        (self.dir / "snaps").mkdir(parents=True, exist_ok=True)

        torch.manual_seed(args.seed)
        self.net = Net(args.hidden, args.gru, args.skip).to(self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr[0], eps=1e-5, fused=True)
        foes = self.foes()
        self.other_rules = [m["from"] for m in foes if m["rules"] != rules]
        if self.other_rules:
            print("주의: 다른 규칙으로 배운 상대: " + ", ".join(self.other_rules), flush=True)
        self.pool = Pool(foes, args.pool, self.device)
        if args.resume:
            self.restore(load(self.dir / "last.pt"))
            if args.no_habits:
                self.net.hide_habits()
        else:
            if args.init:
                self.net.load_state_dict(load(args.init)["net"])
            if args.no_habits:
                self.net.hide_habits()
            if not args.hunt:
                self.snapshot()
        self.next_snap = self.after(args.snap_every)
        self.next_eval = self.after(args.eval_every)
        self.pool.draw(self.rng())

        # 사냥꾼은 고정된 AI만 상대한다
        self.seats = Seats(args.envs, [0, 1, 0] if args.hunt else args.share)
        known = np.load(self.dir / "tables.npy") if (self.dir / "tables.npy").exists() else None
        n = self.seats.rules
        self.rule_foes = tables.Breed(n, args.seed, known) if n else None
        self.tally = Tally(self.seats, self.pool, self.rule_foes)
        # 이어 할 때 지난 시드의 전투를 되풀이하지 않는다.
        # 환경마다 1씩 더하므로 시드끼리는 크게 벌린다
        seed = args.seed * 10_000_000_000 + self.steps
        self.sim = sim_type(
            args.envs,
            seed=seed,
            bots=self.seats.bots,
            gamma=args.gamma,
            late=tuple(args.late),
            varied=args.varied,
            threads=args.threads,
        )
        if self.seats.bots:
            self.sim.set_foes(FOES)
        torch.manual_seed(seed)
        self.mine, self.old_rows = (
            torch.from_numpy(x).to(self.device) for x in (self.seats.mine, self.seats.old_rows)
        )
        self.data = Rollout(args.rollout, len(self.mine), self.device)
        self.recall = bool(args.gru) or any(MARK in g for g in self.pool.guests)
        self.fresh = torch.ones(2 * args.envs, dtype=torch.bool, device=self.device)
        self.data.fresh[-1] = True
        # 정책과 가치망의 기억. 가치망의 것은 update에서 한꺼번에 계산한다
        self.h = self.v_next = torch.zeros(len(self.mine), args.gru, device=self.device)
        obs, live = self.sim.reset_batch()
        self.see(len(self.data.obs) - 1, obs)
        self.data.live[-1] = self.upload([live])
        self.writer = SummaryWriter(self.dir / "tb", purge_step=self.steps or None)

        if not args.resume:
            self.save()

    def after(self, every: int) -> int:
        """다음 배수. 이어 해도 같은 지점에서 저장하고 평가한다."""
        return (self.steps // every + 1) * every if every else 0

    def rng(self) -> random.Random:
        return random.Random(self.args.seed * 1_000_003 + self.rollouts)

    # 저장

    def foes(self) -> list[dict]:
        """노리는 모델이나 손님. 원본은 학습하며 덮어써질 수 있어 베껴 둔 것만 읽는다."""
        a, room = self.args, self.dir / "foes"
        given = [a.hunt] if a.hunt else a.guests
        if not a.resume or (a.guests is not None and not a.hunt):
            models = [{"from": str(p), **load(p)} for p in given or []]
            room.mkdir(exist_ok=True)
            for old in room.glob("*.pt"):
                old.unlink()
            for i, m in enumerate(models):
                kept = {k: m[k] for k in ("from", "net", "rules", "late", "steps")}
                self.write(kept, room / f"{i:02d}.pt")
        models = [load(p) for p in sorted(room.glob("*.pt"))]
        if not a.hunt:
            a.guests = [m["from"] for m in models]
        return models

    def model(self) -> dict:
        """export와 evaluate가 읽는 것. 늦음은 평가와 웹에서 쓸 값이다."""
        net = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
        return {"net": net, "rules": self.rules, "late": evaluate.LATE, "steps": self.steps}

    def snapshot(self) -> None:
        model = self.model()
        self.write(model, self.dir / "snaps" / f"{self.steps:010d}.pt")
        self.pool.add(self.steps, model["net"])

    def save(self) -> None:
        more = {"opt": self.opt.state_dict(), "rollouts": self.rollouts}
        more["old"] = [s for s, _ in self.pool.old]
        self.write(self.model() | more, self.dir / "last.pt")

    @staticmethod
    def write(what: dict, path: Path) -> None:
        """쓰다가 멈춰도 앞의 파일이 남게 한다."""
        part = path.with_suffix(".tmp")
        torch.save(what, part)
        part.replace(path)

    def restore(self, last: dict) -> None:
        if last["rules"] != self.rules:
            raise ValueError("대전 규칙이 바뀌었다. 새 이름과 --init으로 이어 배운다")
        self.net.load_state_dict(last["net"])
        self.opt.load_state_dict(last["opt"])
        self.steps, self.rollouts = last["steps"], last["rollouts"]
        for steps in last["old"]:
            self.pool.add(steps, load(self.dir / "snaps" / f"{steps:010d}.pt")["net"])

    # 학습

    def see(self, t: int, obs: np.ndarray) -> None:
        self.rule_obs = obs[self.seats.rule_rows]
        self.now = torch.from_numpy(obs).to(self.device)
        self.data.obs[t] = self.now[self.mine]

    def upload(self, rows: list[np.ndarray]) -> torch.Tensor:
        """배우는 행만. 작은 배열은 스텝마다 보내면 느려 모아서 보낸다."""
        return torch.from_numpy(np.stack(rows)[:, self.seats.mine]).to(self.device)

    def forget(self, t: int, episodes: list[dict]) -> None:
        """새 경기를 시작한 환경의 두 행"""
        self.fresh = torch.zeros_like(self.fresh)
        if over := matches_over(episodes):
            self.fresh.view(-1, 2)[over] = True
        self.data.fresh[t] = self.fresh[self.mine]

    def new_foe(self, envs: np.ndarray) -> None:
        """경기 중에 상대가 바뀐 환경. 배우는 쪽도 앞의 상대를 잊는다."""
        self.data.fresh[-1] |= torch.from_numpy(envs[self.seats.mine // 2]).to(self.device)

    @torch.no_grad()
    def collect(self) -> None:
        d = self.data
        self.now_actions = torch.zeros(2 * self.args.envs, dtype=torch.int64, device=self.device)
        d.start()
        results = []
        self.v_h, self.starts = self.v_next, []
        for t in range(self.args.rollout):
            if t % self.args.bptt == 0:
                self.starts.append(self.h)
            logits, self.h = self.net.step(d.obs[t], self.h, d.fresh[t])
            logp = logits.log_softmax(-1)
            d.actions[t] = pick(logp)
            d.logp[t] = logp.gather(-1, d.actions[t][:, None]).squeeze(-1)
            self.now_actions[self.mine] = d.actions[t]
            if len(self.old_rows):
                self.now_actions[self.old_rows] = self.pool.act(
                    self.now[self.old_rows], self.fresh[self.old_rows] if self.recall else None
                )
            actions = self.now_actions.cpu().numpy()
            if self.rule_foes:
                actions[self.seats.rule_rows] = self.rule_foes.act(self.rule_obs)
            obs, rewards, dones, live, episodes = self.sim.step_batch(actions)
            if self.args.stall:
                for e in episodes:
                    if e["timeout"]:
                        rewards[2 * e["env"] : 2 * e["env"] + 2] -= self.args.stall
            results.append((rewards, dones, live))
            self.see(t + 1, obs)
            if self.recall:
                self.forget(t + 1, episodes)
            for e in episodes:
                self.tally.add(e)
        for to, rows in zip((d.rewards, d.dones, d.live[1:]), zip(*results), strict=True):
            to.copy_(self.upload(rows))
        self.steps += d.actions.numel()
        self.rollouts += 1

    def update(self) -> dict[str, float]:
        a, d = self.args, self.data
        part = self.steps / a.steps
        lr = slide(*a.lr, part)
        ent = slide(*a.entropy, part / a.entropy_until)
        for group in self.opt.param_groups:
            group["lr"] = lr
        with torch.no_grad():
            if a.gru:
                values, v_h = self.net.v(d.obs, self.v_h, d.fresh)
                values, self.v_next = values.squeeze(-1), v_h[-2].clone()
            else:
                values = self.net.value(d.obs)
            adv = advantages(d.rewards, d.dones, values, a.gamma, a.lam)
            returns = adv + values[:-1]
            explained = 1 - (returns - values[:-1]).var() / returns.var().clamp(min=1e-8)
        flat = {"obs": d.obs[:-1], "live": d.live[:-1], "actions": d.actions, "logp": d.logp}
        flat |= {"adv": adv, "returns": returns}
        if a.gru:
            # 순서대로 배우도록 행을 bptt 길이로 자른 줄을 섞는다
            flat["fresh"] = d.fresh[:-1]
            flat = {k: v.unflatten(0, (-1, a.bptt)).transpose(0, 1).flatten(1, 2)
                    for k, v in flat.items()}  # fmt: skip
            inner = v_h[a.bptt - 1 : -2 : a.bptt]
            memory = {"pi_h": torch.cat(self.starts), "v_h": torch.cat([self.v_h, *inner])}
        else:
            flat = {k: v.flatten(0, 1) for k, v in flat.items()}
        seen: dict[str, list[torch.Tensor]] = defaultdict(list)
        updates = 0
        for index in self.batches(flat["adv"].shape[-1]):
            if a.gru:
                batch = {k: v[:, index] for k, v in flat.items()}
                batch |= {k: v[index] for k, v in memory.items()}
            else:
                batch = {k: v[index] for k, v in flat.items()}
            out = losses(self.net, batch, a.clip)
            for k, v in out.items():
                seen[k].append(v.detach())
            if out["kl"] > a.max_kl:
                break
            loss = out["policy"] + a.value_coef * out["value"] - ent * out["entropy"]
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), a.max_grad)
            self.opt.step()
            updates += 1
        stats = {f"train/{k}": torch.stack(v).mean().item() for k, v in seen.items()}
        live = flat["live"]
        used = torch.bincount(flat["actions"][live], minlength=DUEL_ACTS) / live.sum().clamp(min=1)
        stats |= {f"act/{n}": x for n, x in zip(ACTIONS, used.tolist(), strict=True)}
        return stats | {
            "train/kl_last": seen["kl"][-1].item(),
            "train/explained_variance": explained.item(),
            "train/updates": updates,
            "train/live": live.float().mean().item(),
            "train/lr": lr,
            "train/entropy_coef": ent,
        }

    def batches(self, total: int):
        count = max(1, round(self.data.actions.numel() / self.args.batch))
        for _ in range(self.args.epochs):
            yield from torch.randperm(total, device=self.device).tensor_split(count)

    def evaluate(self) -> None:
        play, me = evaluate.player(self.args.eval_rounds), self.model()
        me = me if self.args.gru else pack([me])
        if self.args.hunt:
            rows = evaluate.hunt_table(play, me, evaluate.model(self.dir / "foes" / "00.pt"))
        else:
            rows = evaluate.table(play, me)
        print(evaluate.show(rows), flush=True)
        for r in rows:
            self.writer.add_scalar(f"eval/{r.name.replace(' ', '_')}", r.value, self.steps)
        with (self.dir / "eval.jsonl").open("a") as f:
            line = {"steps": self.steps, "rows": evaluate.records(rows)}
            if self.other_rules:
                line["other_rules"] = self.other_rules
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def run(self) -> None:
        a = self.args
        while self.steps < a.steps and not self.stopping:
            began, before = time.perf_counter(), self.steps
            if self.rollouts % a.pool_every == 0:
                changed = self.pool.draw(self.rng())
                if self.seats.past:
                    envs = np.zeros(a.envs, bool)
                    envs[self.seats.in_past] = np.isin(
                        np.arange(self.seats.past) * GROUPS // self.seats.past, changed
                    )
                    self.new_foe(envs)
                if self.seats.bots:
                    self.sim.set_foes(harder(self.tally.bot_rates()))
            self.collect()
            collected = time.perf_counter()
            stats = self.update() | self.tally.means()
            if self.rule_foes and self.rollouts % a.breed_every == 0:
                genes = self.rule_foes.genes.copy()
                self.rule_foes.breed()
                envs = np.zeros(a.envs, bool)
                envs[self.seats.in_rules] = (genes != self.rule_foes.genes).any(1)
                self.new_foe(envs)
            guests = {k: v for k, v in self.pool.won.items() if k < 0 and v}
            stats |= {f"win/guest{-1 - k}": sum(v) / len(v) for k, v in guests.items()}
            ended = time.perf_counter()
            stats["time/steps_per_second"] = (self.steps - before) / (ended - began)
            stats["time/collect_part"] = (collected - began) / (ended - began)
            for k, v in stats.items():
                self.writer.add_scalar(k, v, self.steps)
            if self.rollouts % a.log_every == 0:
                self.report(stats)
            if self.steps >= self.next_snap and not a.hunt:
                self.snapshot()
                self.next_snap = self.after(a.snap_every)
            if self.rollouts % a.save_every == 0:
                self.save()
            if a.eval_every and self.steps >= self.next_eval:
                self.save()
                self.evaluate()
                self.next_eval = self.after(a.eval_every)
        self.save()
        self.writer.close()

    def report(self, stats: dict[str, float]) -> None:
        names = {"win/bot_Mix": "Mix", "win/bots_min": "봇 최저", "win/past": "예전"}
        names |= {"win/rules": "단순한 방법"}
        names |= {"self/timeout": "시간 초과", "train/entropy": "엔트로피", "train/kl": "KL"}
        shown = "  ".join(f"{n} {stats[k]:.3f}" for k, n in names.items() if k in stats)
        speed = stats["time/steps_per_second"]
        print(f"{self.steps / 1e6:8.2f}M  {speed / 1e3:6.1f}k/s  {shown}", flush=True)


def count(text: str) -> int:
    """1e8처럼 적을 수 있게 한다."""
    return int(float(text))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("name", help="runs/duel/ 아래에 만들 이름")
    p.add_argument("--resume", action="store_true", help="멈춘 학습을 잇는다. 준 설정만 바꾼다")
    p.add_argument("--init", help="이 모델의 가중치에서 시작한다 (이어 배우기)")
    p.add_argument("--hunt", help="이 모델만 상대로 배운다 (사냥꾼)")
    p.add_argument(
        "--guests",
        nargs="*",
        help="예전의 나에 늘 넣어 둘 모델. 이어 할 때 주면 그 모델들로 바꾼다",
    )
    p.add_argument("--steps", type=count, default=100_000_000)
    p.add_argument(
        "--share",
        type=float,
        nargs="+",
        default=[0.5, 0.3, 0.2],
        help="상대의 비율: 지금의 나, 예전의 나, 봇, 단순한 방법(적지 않으면 0)",
    )
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--gru", type=int, default=0, help="기억의 크기. 0이면 기억이 없는 망")
    p.add_argument("--skip", action="store_true", help="출력이 앞단의 값도 기억과 나란히 읽는다")
    p.add_argument("--bptt", type=int, default=128, help="GRU를 거슬러 배우는 스텝 수")
    p.add_argument("--no-habits", action="store_true", help="상대의 버릇을 센 칸을 보지 않는다")
    p.add_argument("--batch", type=int, default=16_384)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-kl", type=float, default=0.03)
    p.add_argument("--lr", type=float, nargs=2, default=[3e-4, 1e-4])
    p.add_argument("--entropy", type=float, nargs=2, default=[0.05, 0.01])
    p.add_argument("--entropy-until", type=float, default=0.7, help="이 지점부터 고정한다")
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--max-grad", type=float, default=0.5)
    p.add_argument("--late", type=int, nargs=2, default=[evaluate.LATE] * 2)
    p.add_argument("--varied", type=float, default=0.7, help="정식이 아닌 시작의 비율")
    p.add_argument("--stall", type=float, default=0.0, help="시간 초과로 끝나면 둘 다 잃는 점수")
    p.add_argument("--pool", type=int, default=20, help="남길 예전의 나의 수")
    p.add_argument("--pool-every", type=int, default=10, help="상대를 다시 고를 롤아웃 간격")
    p.add_argument("--breed-every", type=int, default=40, help="단순한 방법을 고치는 롤아웃 간격")
    p.add_argument("--snap-every", type=count, default=5_000_000)
    p.add_argument("--save-every", type=int, default=10, help="last.pt를 쓸 롤아웃 간격")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=count, default=10_000_000, help="0이면 평가하지 않는다")
    p.add_argument("--eval-rounds", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4, help="시뮬레이터의 스레드. 0이면 모두")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--sim-repo", default="sim", help="커밋을 적을 시뮬레이터 저장소")
    return p


def read_args(argv: list[str] | None = None) -> argparse.Namespace:
    """이어 할 때는 저장된 설정을 기본값으로 쓴다."""
    p = parser()
    args = check(p, p.parse_args(argv))
    path = RUNS / args.name / "config.json"
    if not args.resume:
        if path.exists():
            p.error(f"{args.name}은 이미 있다. --resume이나 다른 이름을 쓴다")
        return args
    if not (path.parent / "last.pt").exists():
        p.error(f"{args.name}에 이어 할 모델이 없다")
    if args.hunt:
        p.error("노리는 모델은 바꿀 수 없다. --hunt 없이 잇거나 새 이름을 쓴다")
    saved = json.loads(path.read_text())["args"]
    p.set_defaults(**{k: v for k, v in saved.items() if k not in ("name", "resume", "guests")})
    return check(p, p.parse_args(argv))


def check(p: argparse.ArgumentParser, args: argparse.Namespace) -> argparse.Namespace:
    if not args.late[0] <= evaluate.LATE <= args.late[1]:
        p.error(f"평가와 웹의 늦음 {evaluate.LATE}이 --late에 들어 있어야 한다")
    if args.hunt and args.guests:
        p.error("사냥꾼은 --hunt의 모델만 상대한다. --guests를 함께 쓸 수 없다")
    if args.gru and args.rollout % args.bptt:
        p.error("--rollout은 --bptt의 배수여야 한다")
    return args


def write_config(args: argparse.Namespace, rules: int, module: str | None) -> None:
    """이어 할 때마다 그때의 설정과 코드를 `history`에 더한다."""
    path = RUNS / args.name / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = {"args": vars(args), "rules": rules, "rl": changes(ROOT)}
    now["sim"] = changes((ROOT / args.sim_repo).resolve())
    if module:
        # 커밋보다 확실한, 실제로 학습한 시뮬레이터의 해시
        files = [f for f in sorted(Path(module).parent.iterdir()) if f.suffix in (".so", ".py")]
        digest = hashlib.sha256(b"".join(f.read_bytes() for f in files))
        now["module"] = digest.hexdigest()[:16]
    history = json.loads(path.read_text())["history"] if path.exists() else []
    text = json.dumps(now | {"history": [*history, now]}, ensure_ascii=False, indent=1)
    path.write_text(text)


def main() -> None:
    args = read_args()
    import maple_sim

    sizes = (maple_sim.DUEL_OBS, maple_sim.DUEL_FULL, maple_sim.DUEL_ACTS)
    if sizes != (DUEL_OBS, DUEL_FULL, DUEL_ACTS):
        raise SystemExit(f"시뮬레이터의 관측과 행동이 다르다: {sizes}")
    torch.set_num_threads(args.torch_threads)
    rules = maple_sim.duel_rules()
    trainer = Trainer(args, maple_sim.DuelVecSim, rules)
    write_config(args, rules, maple_sim.__file__)

    def stop(*_) -> None:
        print("이번 롤아웃까지 하고 저장한다", flush=True)
        trainer.stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    trainer.run()


if __name__ == "__main__":
    main()
