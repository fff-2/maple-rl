"""미리 해 보고 고른 답을 정책에게 가르친다(expert iteration). 결과는 `train_ppo.py --resume`으로 이어서 학습할 수 있다.

1. 지금 정책으로 여러 전투를 진행하며 장면을 모은다.
2. 장면마다 할 수 있는 행동을 하나씩 해 보고, 그 뒤 몇 초를 지금 정책대로 싸워 점수를 잰다(`VecSim.look_ahead`).
   난수를 새로 뽑아 재므로 앞으로 나올 패턴을 정책이 미리 알게 되지는 않는다.
3. 점수가 높은 행동을 더 자주 고르도록 정책을 고친다. 정책이 좋아지면 2의 점수도 정확해지므로 되풀이한다.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from evaluate import evaluate, model_policy, show
from export_actor import pack
from grow import heads
from gym_wrapper import SimVecEnv
from networks import policy_kwargs

ROOT = Path(__file__).resolve().parent


def targets(scores: torch.Tensor, prior: torch.Tensor, temperature: float) -> torch.Tensor:
    """원래 확률에, 점수가 높은 행동일수록 큰 값을 곱한다. 쓸 수 없는 행동(-inf)은 0이다.

    점수가 비슷하면 원래 하던 대로 둔다. 몇 초 안에는 차이가 드러나지 않는 행동까지 지우지 않기 위해서다.
    """
    floor = 0.02  # 원래 거의 하지 않던 행동도 점수가 높으면 늘릴 수 있게 한다
    return ((prior + floor).log() + scores / temperature).softmax(-1)


def collect(sim, policy, obs, mask, args, rng, seed: int):
    """전투를 진행하면서 스텝마다 전투 몇 개를 골라 행동별 점수를 잰다."""
    device = policy.device
    file = pack([policy], args.job, args.damage_mult)
    kept, ended = [], []
    for t in range(args.rollout):
        # 할 수 있는 행동이 하나뿐인 장면은 배울 것이 없다
        free = np.flatnonzero(mask.sum(1) > 1)
        picked = rng.choice(free, min(args.per_step, len(free)), replace=False)
        scores = sim.look_ahead(file, picked, args.depth, args.samples, seed + (t << 40))
        with torch.no_grad():
            logits, _ = heads(
                policy, torch.as_tensor(obs, device=device), torch.as_tensor(mask, device=device)
            )
            probs = logits.softmax(-1)
            act = torch.multinomial(probs, 1)[:, 0].cpu().numpy()
        prior = probs.cpu().numpy()[picked]
        kept.append((obs[picked].copy(), mask[picked].copy(), scores, prior))
        # 점수를 잰 전투의 절반은 가장 좋은 행동을 해서, 더 잘 싸웠을 때의 장면도 만난다
        lead = rng.random(len(picked)) < 0.5
        act[picked[lead]] = scores[lead].argmax(1)
        obs, _, _, mask, done = sim.step_batch(act.astype(np.int64))
        ended += done
    return [np.concatenate(x) for x in zip(*kept, strict=True)], ended, obs, mask


def learn(policy, opt, data, args) -> tuple[float, float]:
    device = policy.device
    joined = (np.concatenate(x) for x in zip(*data, strict=True))
    obs, mask, scores, prior = (torch.as_tensor(x, device=device) for x in joined)
    want = targets(scores, prior, args.temperature)
    policy.set_training_mode(True)
    losses, same = [], []
    for _ in range(args.epochs):
        for i in torch.randperm(len(obs), device=device).split(args.batch_size):
            logits, _ = heads(policy, obs[i], mask[i])
            logp = logits.log_softmax(-1)
            p = want[i]
            loss = (p * (p.clamp_min(1e-12).log() - logp)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            same.append((logits.argmax(1) == p.argmax(1)).float().mean())
    policy.set_training_mode(False)
    return torch.stack(losses).mean().item(), torch.stack(same).mean().item()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--start", help="처음 정책으로 쓸 모델 zip. 비우면 아무것도 모르는 정책")
    p.add_argument("--net", type=int, nargs="+", default=[256, 256])
    p.add_argument("--job", default="basic")
    p.add_argument("--damage-mult", type=float, default=3.0)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--rollout", type=int, default=128, help="한 번에 진행하는 스텝 수")
    p.add_argument("--per-step", type=int, default=128, help="스텝마다 점수를 잴 전투 수")
    p.add_argument("--depth", type=int, default=45, help="내다보는 스텝 수. 15가 1초")
    p.add_argument("--samples", type=int, default=1, help="행동마다 해 보는 미래의 수")
    p.add_argument(
        "--temperature", type=float, default=0.3, help="작을수록 가장 좋은 행동만 배운다"
    )
    p.add_argument("--keep", type=int, default=16, help="다시 배울 최근 묶음의 수")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--late-start", type=float, nargs=2, default=(0.7, 0.05))
    p.add_argument("--late-wear", type=float, default=0.5)
    p.add_argument("--late-altar", type=float, default=0.2)
    p.add_argument("--skull-lost", type=float, default=-16.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-episodes", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(2)
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))
    env = SimVecEnv(
        args.n_envs,
        seed=args.seed * 100_000_000 + 70_000_000,
        job=args.job,
        damage_mult=args.damage_mult,
        skull_lost=args.skull_lost,
        late_start=tuple(args.late_start),
        late_wear=args.late_wear,
        late_altar=args.late_altar,
        threads=args.threads,
    )
    model = MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs(args.net),
        seed=args.seed,
        device=args.device,
    )
    if args.start:
        take_over(model.policy, MaskablePPO.load(args.start, device=args.device).policy)
    policy = model.policy
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    rng = np.random.default_rng(args.seed)
    data: deque = deque(maxlen=args.keep)
    env.reset()
    obs, mask = env.sim.reset_batch(None)
    best, start = (-1.0, -1.0), time.perf_counter()
    for r in range(args.rounds + 1):
        if r % args.eval_every == 0:
            result = evaluate(
                model_policy(model), episodes=args.eval_episodes, damage_mult=args.damage_mult
            )
            took = (time.perf_counter() - start) / 60
            show(f"{r:4d}번째 {took:5.0f}분", result)
            with (run / "eval.jsonl").open("a") as f:
                f.write(json.dumps({"round": r, "minutes": took, **result}) + "\n")
            model.save(run / "last.zip")
            if (score := (result["clear_rate"], result["damage"])) > best:
                best = score
                model.save(run / "best.zip")
        if r == args.rounds:
            break
        new, ended, obs, mask = collect(env.sim, policy, obs, mask, args, rng, (r + 1) << 52)
        data.append(new)
        loss, same = learn(policy, opt, data, args)
        won = np.mean([e["outcome"] == "clear" for e in ended]) if ended else float("nan")
        print(
            f"{r + 1:4d}  장면 {sum(len(d[0]) for d in data):,}  차이 {loss:.3f}  같은 선택 {same:.0%}"
            f"  연습 전투 클리어 {won:.0%}",
            flush=True,
        )


def take_over(new, old) -> None:
    """가중치를 옮긴다. 나중에 더한 관측(맨 뒤)은 0으로 시작해 처음에는 영향을 주지 않는다."""
    mine = new.state_dict()
    for key, value in old.state_dict().items():
        if value.shape != mine[key].shape:
            wide = torch.zeros_like(mine[key])
            wide[:, : value.shape[1]] = value
            value = wide
        mine[key] = value
    new.load_state_dict(mine)


if __name__ == "__main__":
    main()
