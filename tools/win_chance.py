"""지금부터 AI가 싸우면 이길 확률을 맞히는 작은 신경망. 웹의 예상 승률 표시에 쓴다.

AI가 실제로 싸운 전투의 순간들과 그 전투의 승패로 배운다. 승패가 정답이므로 숫자의 뜻이 곧 승률이다.
직접 플레이에서 나오는 낯선 상황도 맞히도록, 전투의 일부는 엉뚱하게 움직이다가 AI에게 넘긴다(넘긴 뒤만 배운다).

사용법:
  python -m tools.win_chance play 모델.zip --seed 5000000000 --out runs/win/train1.npz
  python -m tools.win_chance fit runs/win/train*.npz --test runs/win/test.npz --out sim/web/ai/basic_win.bin
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import struct
from pathlib import Path

import maple_sim
import numpy as np
import torch
from torch import nn

MAGIC = b"WIN1"
# 익스트림의 규칙. `sim_core`의 `EnvDef::set_extreme`과 같다
EXTREME = {"random_threads": 1.0, "mist_damage": 0.3, "downed_damage": 0.2, "hit_damage": 1.5}
# (데미지 배율, 전투의 비율). AI가 배운 1.5배를 가장 많이 본다
MULTS = [(1.5, 0.6), (0.8, 0.04), (1.0, 0.1), (1.2, 0.1), (2.0, 0.1), (3.0, 0.06)]
# 제한시간이 아슬아슬해 승률이 급하게 바뀌는 배율
CLOSE = [(1.05, 0.1), (1.1, 0.2), (1.15, 0.2), (1.2, 0.15), (1.25, 0.15), (1.3, 0.1), (1.4, 0.1)]
STARTS = {
    "late_start": (0.5, 0.1),
    "late_scythe": 1.0,
    "brink": 0.35,
    "hurt": 0.4,
    "skulls": (0.15, 2),
    "mid_skulls": 0.15,
    "random_start": 0.5,
}
MESSY = 0.4  # 엉뚱하게 움직이다가 AI에게 넘기는 전투의 비율


def extra(extreme: bool, mult: float) -> list[float]:
    return [float(extreme), math.log(mult)]


def spare(obs, extra):
    """쉬지 않고 때린다고 할 때 시간이 얼마나 남거나 모자라는지(100초 단위).

    `extra`와 이 값을 관측 뒤에 붙인 것이 `policy_mlp.rs`의 `win_extra`와 같다.
    """
    at = {name: i for name, i, _ in maple_sim.obs_layout()}
    left = obs[:, at["time_left"]] * 600
    need = obs[:, at["boss_hp_ratio"]] * 585 / np.exp(extra[:, 1])
    return np.clip((left - need) / 100, -3, 3)


def cases(n: int, mults=MULTS) -> list[tuple[bool, float, int]]:
    return [(ext, m, max(1, round(n * share / 2))) for ext in (False, True) for m, share in mults]


def play(
    policy, n: int, seed: int, every: float, threads: int, starts: dict, messy: float, mults=MULTS
):
    """전투마다 AI가 맡은 뒤의 순간을 평균 `every`스텝마다 하나씩 모은다."""
    rng = np.random.default_rng(seed)
    device = policy.device
    # 새 관측과 새 행동은 맨 뒤에 붙으므로 예전 모델은 앞부분만 본다
    seen, moves = policy.observation_space.shape[0], policy.action_space.n
    sims, extras = [], []
    for i, (ext, mult, size) in enumerate(cases(n, mults)):
        rules = EXTREME if ext else {}
        sim = maple_sim.VecSim(
            size, seed=seed + i * 1_000_000, threads=threads, damage_mult=mult, **rules, **starts
        )
        sims.append([sim, *sim.reset_batch(seed + i * 1_000_000)])
        extras += [extra(ext, mult)] * size
    sizes = [len(s[1]) for s in sims]
    cuts, total = np.cumsum(sizes)[:-1], sum(sizes)
    extras = np.array(extras, np.float32)
    # 이 스텝부터 AI가 싸운다
    takeover = np.where(rng.random(total) < messy, rng.integers(1, 3000, total), 0)
    won = np.full(total, -1, np.int8)
    rows, owners, step = [], [], 0
    while (won < 0).any():
        obs, mask = (np.concatenate([s[k] for s in sims]) for k in (1, 2))
        live = won < 0
        pick = live & (step >= takeover) & (rng.random(total) < 1 / every)
        pick |= live & (step == takeover)
        rows.append(obs[pick].astype(np.float16))
        owners.append(np.flatnonzero(pick))
        with torch.no_grad():
            o = torch.as_tensor(obs[:, :seen], device=device)
            m = torch.as_tensor(mask[:, :moves], device=device)
            act = policy.get_distribution(o, action_masks=m).distribution.logits.argmax(1)
        act = act.cpu().numpy().astype(np.int64)
        wild = (step < takeover) & (rng.random(total) < 0.3)
        if wild.any():
            act[wild] = (rng.random((wild.sum(), mask.shape[1])) * mask[wild]).argmax(1)
        base = 0
        for s, a, size in zip(sims, np.split(act, cuts), sizes, strict=True):
            s[1], _, _, s[2], done = s[0].step_batch(a)
            for e in done:
                at = base + e["env"]
                if won[at] < 0:
                    won[at] = e["outcome"] == "clear"
            base += size
        step += 1
    owner = np.concatenate(owners)
    return {
        "obs": np.concatenate(rows),
        "extra": extras[owner],
        "won": won[owner],
        "battle": owner,
        "early": takeover[owner] == 0,
    }


class WinNet(nn.Module):
    def __init__(self, sizes: list[int]):
        super().__init__()
        self.sizes = sizes
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in itertools.pairwise(sizes))

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        return self.layers[-1](x).squeeze(-1)


def load(paths: list[Path]) -> dict[str, np.ndarray]:
    """여러 파일을 합친다. 전투 번호는 겹치지 않게 한다."""
    parts, start = [], 0
    for p in paths:
        d = dict(np.load(p))
        d["battle"] = d["battle"] + start
        start = d["battle"].max() + 1
        parts.append(d)
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def inputs(d, device):
    obs = d["obs"].astype(np.float32)
    x = np.concatenate([obs, d["extra"], spare(obs, d["extra"])[:, None]], 1).astype(np.float32)
    return torch.as_tensor(x, device=device), torch.as_tensor(d["won"], device=device).float()


def fit(x, y, battle, hidden: list[int], epochs: int, lr: float, decay: float, seed: int = 0):
    """전투의 10%는 떼어 두고, 거기서 가장 잘 맞힌 때의 가중치를 쓴다."""
    torch.manual_seed(seed)
    held = torch.as_tensor(battle % 10 == seed % 10, device=x.device)
    train, check = (~held).nonzero().squeeze(1), held.nonzero().squeeze(1)
    net = WinNet([x.shape[1], *hidden, 1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=decay)
    steps = epochs * math.ceil(len(train) / 4096)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    loss_of = nn.functional.binary_cross_entropy_with_logits
    best, kept = math.inf, None
    for _ in range(epochs):
        for at in train[torch.randperm(len(train), device=x.device)].split(4096):
            loss = loss_of(net(x[at]), y[at])
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
        with torch.no_grad():
            now = loss_of(net(x[check]), y[check]).item()
        if now < best:
            best, kept = now, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(kept)
    return net, best


def pack(nets: list[WinNet], job: str, damage_mult: float) -> bytes:
    """`export_actor.py`의 `pack`과 같은 형식이고 맨 앞만 다르다."""
    body = b"".join(
        t.detach().cpu().numpy().astype("<f2").tobytes()
        for net in nets
        for layer in net.layers
        for t in (layer.weight, layer.bias)
    )
    head = json.dumps({"class": job, "damage_mult": damage_mult, "nets": [n.sizes for n in nets]})
    return MAGIC + struct.pack("<I", len(head.encode())) + head.encode() + body


def report(p: np.ndarray, d: dict[str, np.ndarray]) -> None:
    """예측한 승률과 실제 승률을 견준다. 한 전투의 순간들은 서로 닮아 오차는 전투 수로 본다."""
    y = d["won"].astype(float)
    q = np.clip(p, 1e-6, 1 - 1e-6)
    print(
        f"브라이어 {np.mean((p - y) ** 2):.4f} (늘 평균만 말하면 {y.var():.4f}), "
        f"로그 손실 {-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)):.4f}, "
        f"치우침 {np.mean(p - y):+.1%}"
    )
    edges = [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99, 1.0001]
    for a, b in itertools.pairwise(edges):
        at = (p >= a) & (p < b)
        if at.any():
            print(
                f"  예측 {a:.0%}~{min(b, 1):.0%}: 평균 예측 {p[at].mean():.1%}, 실제 {y[at].mean():.1%} "
                f"({at.sum()}순간, {len(np.unique(d['battle'][at]))}전투)"
            )
    mult = np.exp(d["extra"][:, 1]).round(2)
    for ext in (0, 1):
        for m in np.unique(mult):
            at = (d["extra"][:, 0] == ext) & (mult == m)
            print(
                f"  {'익스트림' if ext else '하드'} {m:g}배: 예측 {p[at].mean():.1%}, 실제 {y[at].mean():.1%}"
            )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="do", required=True)
    a = sub.add_parser("play")
    a.add_argument("model", type=Path)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--battles", type=int, default=4096)
    a.add_argument("--every", type=float, default=100.0)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--plain", action="store_true", help="새 전투만 (웹에서 처음부터 싸우는 조건)")
    a.add_argument("--close", action="store_true", help="시간이 아슬아슬한 배율만")
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("fit")
    a.add_argument("data", type=Path, nargs="+")
    a.add_argument("--test", type=Path, required=True)
    a.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    a.add_argument("--epochs", type=int, default=25)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--decay", type=float, default=0.1)
    a.add_argument("--nets", type=int, default=1, help="따로 배워 평균 낼 신경망의 수")
    a.add_argument("--job", default="basic")
    a.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.do == "play":
        from sb3_contrib import MaskablePPO

        policy = MaskablePPO.load(args.model, device=device).policy
        starts, messy = ({}, 0.0) if args.plain else (STARTS, MESSY)
        d = play(
            policy,
            args.battles,
            args.seed,
            args.every,
            args.threads,
            starts,
            messy,
            CLOSE if args.close else MULTS,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, **d)
        print(f"{args.out}: {len(np.unique(d['battle']))}전투, {len(d['won'])}순간")
        return
    d = load(args.data)
    x, y = inputs(d, device)
    nets = []
    for seed in range(args.nets):
        net, loss = fit(x, y, d["battle"], args.hidden, args.epochs, args.lr, args.decay, seed)
        print(f"신경망 {seed}: 떼어 둔 전투의 로그 손실 {loss:.4f}")
        nets.append(net)
    t = load([args.test])
    with torch.no_grad():
        guess = torch.stack([n(inputs(t, device)[0]).sigmoid() for n in nets]).mean(0)
    report(guess.cpu().numpy(), t)
    if args.out:
        args.out.write_bytes(data := pack(nets, args.job, 1.5))
        print(f"{args.out}  {len(data) / 1e6:.2f}MB")


if __name__ == "__main__":
    main()
