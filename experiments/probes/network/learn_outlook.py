"""신경망이 `after_*` 32칸을 나머지 관측 490칸만 보고 맞힐 수 있는가.

learn_outlook.py 모델.zip      모델이 싸운 장면을 모아 여러 크기의 신경망으로 가르치고, 안 배운 전투에서 잰다
판단이 갈리는 실(`after_thread`)은 닿는지를 얼마나 맞히는지와 시각의 오차를 따로 본다.
"""

import argparse
import time

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from torch import nn

from methods.coach import GOAL
from tools.grow import heads

OLD = 490


def net(width: int, depth: int, out: int) -> nn.Sequential:
    layers, size = [], OLD
    for _ in range(depth):
        layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.GELU()]
        size = width
    return nn.Sequential(*layers, nn.Linear(size, out)).cuda()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--rows", type=int, default=1_000_000)
    p.add_argument("--seconds", type=float, default=25, help="신경망마다 배우는 시간")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    sim = maple_sim.VecSim(args.n, seed=3_680_000_000, threads=args.threads, **GOAL)
    obs, mask = sim.reset_batch(3_680_000_000)
    keep, step = [], 0
    # 전투의 1/8은 시험에만 쓴다. 이웃한 스텝은 거의 같으므로 드문드문 모은다
    while sum(map(len, keep)) < args.rows:
        with torch.no_grad():
            o, m = torch.as_tensor(obs, device="cuda"), torch.as_tensor(mask, device="cuda")
            logits = heads(policy, o[:, : policy.observation_space.shape[0]], m)[0]
            act = torch.distributions.Categorical(logits=logits).sample().cpu().numpy()
        if step > 200 and step % 4 == 0:
            keep.append(obs.copy())
        obs, _, _, mask, _ = sim.step_batch(act.astype(np.int64))
        step += 1
    data = torch.as_tensor(np.stack(keep), device="cuda")  # 시간, 전투, 칸
    cut = args.n // 8
    test, train = data[:, :cut].flatten(0, 1), data[:, cut:].flatten(0, 1)
    print(f"배움 {len(train):,} 시험 {len(test):,}")
    can = test[:, OLD : OLD + 8] >= 0
    truth = test[:, OLD : OLD + 8]
    hit = (truth > 0) & can
    print(f"할 수 있는 행동 가운데 실에 닿는 비율 {hit.sum() / can.sum():.1%}")
    for width, depth in ((256, 2), (512, 2), (512, 4)):
        torch.manual_seed(0)
        f = net(width, depth, 32)
        opt = torch.optim.AdamW(f.parameters(), lr=1e-3)
        start, k = time.time(), 0
        while (left := 1 - (time.time() - start) / args.seconds) > 0:
            for g in opt.param_groups:
                g["lr"] = 1e-3 * max(left, 0.02)
            x = train[torch.randint(len(train), (8192,), device="cuda")]
            y, ok = x[:, OLD:], torch.ones_like(x[:, OLD:])
            ok[:, :8] = y[:, :8] >= 0
            loss = ((f(x[:, :OLD]) - y).square() * ok).sum() / ok.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            k += 1
        with torch.no_grad():
            out = torch.cat([f(t[:, :OLD]) for t in test.split(65536)])
        got = out[:, :8]
        said = (got > 0.1) & can
        right = (said & hit).sum()
        gap = (got - truth).abs()[hit & said] / 0.8 * 90
        rest = [
            1
            - (out[:, a:b] - test[:, OLD + a : OLD + b]).square().mean()
            / test[:, OLD + a : OLD + b].var()
            for a, b in ((8, 16), (16, 24), (24, 32))
        ]
        print(
            f"{width}x{depth} ({k}번): 실에 닿음 정밀도 {right / said.sum():.1%} 재현율 {right / hit.sum():.1%}, "
            f"시각 오차 중앙값 {gap.median():.1f}프레임, 4프레임 안 {(gap <= 4).float().mean():.0%} | "
            f"설명한 비율 공격 {rest[0]:.2f} 안개 {rest[1]:.2f} 여유 {rest[2]:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
