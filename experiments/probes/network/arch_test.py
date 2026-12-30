"""신경망 구조가 병목인지 싸게 재 본다. 같은 장면을 주고 앞일을 얼마나 잘 맞히는지 구조별로 겨룬다.

arch_test.py runs/<이름>/last.zip --keep 장면.pt    (처음에는 장면을 모으고, 있으면 다시 쓴다)

맞힐 것: 1.5초 안에 실에 맞는가, 1.5초 안에 HP가 깎이는가, 앞으로 받을 보상(할인율 0.98).
전투를 나눠 시험하므로 같은 전투의 이웃한 장면이 새지 않는다. 맞히는 일과 싸우는 일은 다르다.
여기서 차이가 없으면 구조를 바꿀 까닭이 약하다는 정도로 읽는다.
"""

import argparse
import time
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from torch import nn

from tools.grow import heads

LAYOUT = {n: (i, k) for n, i, k in maple_sim.obs_layout()}
SIZE = sum(k for _, k in LAYOUT.values())
SEED, SOON, EVERY = 3_510_000_000, 22, 4
ROWS = ("thread_danger", "mist_danger", "attack_danger")
SETS = {  # 이름: 한 개의 길이
    "threads": 4,
    "zones": 6,
    "projectiles": 5,
    "mists": 4,
}


def collect(model: str, n: int, steps: int, mult: float) -> dict[str, torch.Tensor]:
    policy = MaskablePPO.load(model, device="cuda").policy
    sim = maple_sim.VecSim(
        n, seed=SEED, damage_mult=mult, skulls=(1.0, 2), random_threads=1.0, random_start=1.0,
        late_start=(0.5, 0.1), threads=2,
    )  # fmt: skip
    obs, mask = sim.reset_batch(SEED)
    keep, hit, hurt, gain, ends = [], [], [], [], []
    for t in range(steps):
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs, mask))
            action = torch.multinomial(heads(policy, o, m)[0].softmax(-1), 1)[:, 0].cpu().numpy()
        if t % EVERY == 0:
            keep.append(o.half())
        red, hp = (obs[:, LAYOUT[k][0]].copy() for k in ("red_skulls", "hp_ratio"))
        obs, reward, done, mask, results = sim.step_batch(action)
        after = obs.copy()
        for e in results:
            after[e["env"]] = e["obs"]
        lost = np.zeros(n, bool)
        for e in results:
            lost[e["env"]] = e["outcome"] == "deca_out"
        hit.append((after[:, LAYOUT["red_skulls"][0]] > red) | lost)
        hurt.append((after[:, LAYOUT["hp_ratio"][0]] < hp - 1e-4) | lost)
        gain.append(reward.copy())
        ends.append(done.copy())
    hit, hurt, ends = (np.array(v) for v in (hit, hurt, ends))
    back, soon_hit, soon_hurt = np.zeros(n), np.full(n, SOON), np.full(n, SOON)
    y = np.zeros((steps, n, 3), np.float32)
    for t in range(steps - 1, -1, -1):
        back = np.where(ends[t], 0, back) * 0.98 + gain[t]
        for left, what in ((soon_hit, hit), (soon_hurt, hurt)):
            left[:] = np.where(what[t], 0, np.where(ends[t], SOON, np.minimum(left + 1, SOON)))
        y[t] = np.stack([soon_hit < SOON, soon_hurt < SOON, back], 1)
    used = range(0, steps - 300, EVERY)  # 끝부분은 앞일을 다 보지 못했다
    x = torch.stack([keep[t // EVERY] for t in used], 1).cpu()
    return {"x": x, "y": torch.as_tensor(y[list(used)]).transpose(0, 1).contiguous()}


def mlp(size: int, widths: list[int], act=nn.Tanh) -> nn.Sequential:
    parts = []
    for a, b in zip([size, *widths[:-1]], widths, strict=True):
        parts += [nn.Linear(a, b), act()]
    return nn.Sequential(*parts, nn.Linear(widths[-1], 3))


class Residual(nn.Module):
    """SimBa의 모양: LayerNorm을 넣은 잔차 블록."""

    def __init__(self, width: int = 256, blocks: int = 2):
        super().__init__()
        self.first = nn.Linear(SIZE, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 4 * width),
                nn.ReLU(),
                nn.Linear(4 * width, width),
            )
            for _ in range(blocks)
        )
        self.last = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, x):
        h = self.first(x)
        for b in self.blocks:
            h = h + b(h)
        return self.last(h)


class RowCNN(nn.Module):
    """자리별 위험 세 줄(33칸)과 몸 둘레 한 줄(17칸)에 1차원 합성곱을 걸고, 원래 관측에 붙인다."""

    def __init__(self):
        super().__init__()
        self.wide = nn.Sequential(
            nn.Conv1d(4, 32, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.near = nn.Sequential(nn.Conv1d(1, 16, 5, padding=2), nn.ReLU(), nn.Flatten())
        self.body = mlp(SIZE + 32 * 33 + 16 * 17, [256, 256])
        self.register_buffer("place", torch.linspace(-1, 1, 33)[None, None])

    def forward(self, x):
        rows = torch.stack([x[:, LAYOUT[r][0] : LAYOUT[r][0] + 33] for r in ROWS], 1)
        rows = torch.cat([rows, self.place.expand(len(x), 1, 33)], 1)
        at = LAYOUT["thread_near"][0]
        return self.body(torch.cat([x, self.wide(rows), self.near(x[:, None, at : at + 17])], 1))


class GridCNN(nn.Module):
    """앞으로 2초의 실, 공격 범위, 안개를 (시간 8칸 × 자리 65칸) 그림으로 그려 2차원 합성곱에 넣는다."""

    def __init__(self):
        super().__init__()
        self.see = nn.Sequential(
            nn.Conv2d(3, 16, (3, 5), padding=(1, 2)), nn.ReLU(),
            nn.Conv2d(16, 32, (3, 5), stride=(2, 2), padding=(1, 2)), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=(2, 2), padding=1), nn.ReLU(), nn.Flatten(),
        )  # fmt: skip
        self.body = mlp(SIZE + 32 * 2 * 17, [256, 256])
        self.register_buffer("cell", (torch.arange(65) - 32.0) * 28 / 1792)
        self.register_buffer("when", torch.arange(8) / 8.0)

    def paint(self, x):
        def items(name):
            both = [x[:, i : i + k] for i, k in (LAYOUT[name], LAYOUT[name + "_far"])]
            return torch.cat(both, 1).reshape(len(x), -1, SETS[name])

        def draw(there, left, right, at):  # (판, 물체) → (판, 시간, 자리)
            wide = (self.cell > left[..., None]) & (self.cell < right[..., None])
            now = (at[..., None] >= self.when) & (at[..., None] < self.when + 1 / 8)
            now[..., -1] |= at >= 1.0
            return ((there[..., None, None] > 0) & now[..., None] & wide[..., None, :]).any(1)

        t, z, m = items("threads"), items("zones"), items("mists")
        half = 32 / 1792
        threads = draw(t[..., 0], t[..., 1] - half, t[..., 1] + half, t[..., 3] * 0.66)
        zones = draw(z[..., 0], z[..., 1], z[..., 2], z[..., 5].clamp(min=0))
        mists = draw(m[..., 0], m[..., 1] - 3 * half, m[..., 1] + 3 * half, m[..., 3].clamp(min=0))
        return torch.stack([threads, zones, mists], 1).float()

    def forward(self, x):
        with torch.no_grad():
            picture = self.paint(x)
        return self.body(torch.cat([x, self.see(picture)], 1))


class Sets(nn.Module):
    """물체마다 같은 작은 신경망을 거쳐 가장 큰 값과 합을 모은다(DeepSets). 원래 관측에 붙인다."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.each = nn.ModuleDict(
            {
                k: nn.Sequential(nn.Linear(w, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
                for k, w in SETS.items()
            }
        )
        self.body = mlp(SIZE + 2 * width * len(SETS), [256, 256])

    def forward(self, x):
        parts = [x]
        for name, width in SETS.items():
            both = [x[:, i : i + k] for i, k in (LAYOUT[name], LAYOUT[name + "_far"])]
            v = torch.cat(both, 1).reshape(len(x), -1, width)
            h = self.each[name](v) * (v[..., :1] > 0)
            parts += [h.amax(1), h.sum(1) / 4]
        return self.body(torch.cat(parts, 1))


KINDS = {
    "mlp256x2": lambda: mlp(SIZE, [256, 256]),
    "mlp512x3": lambda: mlp(SIZE, [512, 512, 512]),
    "relu256x2": lambda: mlp(SIZE, [256, 256], nn.ReLU),
    "simba256": Residual,
    "row_cnn": RowCNN,
    "grid_cnn": GridCNN,
    "sets": Sets,
}


def losses(out, y):
    bce = nn.functional.binary_cross_entropy_with_logits
    return bce(out[:, 0], y[:, 0]), bce(out[:, 1], y[:, 1]), (out[:, 2] - y[:, 2]).square().mean()


def auc(score, label) -> float:
    rank = score.argsort().argsort().double() + 1
    pos = label.sum()
    return ((rank[label > 0].sum() - pos * (pos + 1) / 2) / (pos * (len(label) - pos))).item()


def compete(kind: str, lr: float, seed: int, train, test, seconds: float) -> dict:
    torch.manual_seed(seed)
    net = KINDS[kind]().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    (x, y), (tx, ty) = train, test
    best, start, epoch, worse = None, time.time(), 0, 0
    while time.time() - start < seconds and worse < 3:
        for i in torch.randperm(len(x), device="cuda").split(4096):
            loss = sum(losses(net(x[i].float()), y[i]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        epoch += 1
        with torch.no_grad():
            out = torch.cat([net(b.float()) for b in tx.split(16384)])
            hit, hurt, back = (v.item() for v in losses(out, ty))
        if best is None or hit + hurt + back < best["합"]:
            best = {"합": hit + hurt + back, "맞음 AUC": auc(out[:, 0], ty[:, 0]), "다침 AUC": auc(out[:, 1], ty[:, 1]), "보상 R2": 1 - back, "epoch": epoch}  # fmt: skip
            worse = 0
        else:
            worse += 1
    return best | {"칸": sum(p.numel() for p in net.parameters()), "끝까지": worse >= 3}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--keep", type=Path, required=True)
    p.add_argument("--n", type=int, default=640)
    p.add_argument("--steps", type=int, default=2700)
    p.add_argument("--mult", type=float, default=3)
    p.add_argument("--kinds", nargs="+", default=list(KINDS))
    p.add_argument("--lr", type=float, nargs="+", default=[3e-4, 1e-3])
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--share", type=float, default=1.0, help="학습 장면을 이 비율만 쓴다")
    p.add_argument("--seconds", type=float, default=60)
    args = p.parse_args()
    torch.set_num_threads(1)
    if not args.keep.exists():
        torch.save(collect(args.model, args.n, args.steps, args.mult), args.keep)
    data = torch.load(args.keep)
    x, y = data["x"], data["y"]  # (전투 줄, 시간, 칸)
    cut = len(x) // 8
    y[..., 2] = (y[..., 2] - y[cut:, :, 2].mean()) / y[:cut, :, 2].std()
    used = cut + round((len(x) - cut) * args.share)
    train = tuple(v[cut:used].flatten(0, 1).cuda() for v in (x, y))
    test = tuple(v[:cut].flatten(0, 1).cuda() for v in (x, y))
    print(
        f"학습 {len(train[0]):,}장면, 시험 {len(test[0]):,}장면, 맞음 {test[1][:, 0].mean():.1%}, 다침 {test[1][:, 1].mean():.1%}"
    )
    for kind in args.kinds:
        for lr in args.lr:
            for seed in range(args.seeds):
                r = compete(kind, lr, seed, train, test, args.seconds)
                print(
                    f"{kind:10} lr {lr:g} 시드 {seed}: "
                    + ", ".join(
                        f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
