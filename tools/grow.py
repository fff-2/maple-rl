"""학습된 모델의 실력을 크기나 입력이 다른 새 모델로 옮긴다. 결과는 `train_ppo.py --resume`으로 이어서 학습한다.

새 모델이 직접 플레이하며 만난 장면에서 원래 모델의 행동 확률과 가치를 따라 하게 한다(DAgger 방식 증류).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from core.networks import policy_kwargs
from evaluate import evaluate, model_policy, show

ROOT = Path(__file__).resolve().parents[1]


def heads(policy, obs, mask):
    """막힌 행동을 뺀 행동별 로그 확률과 가치."""
    dist = policy.get_distribution(obs, action_masks=mask).distribution
    return dist.logits, policy.predict_values(obs).squeeze(-1)


def teach(teachers, obs, mask, critics=None):
    """행동별 로그 확률과 가치. 여러 모델이면 행동 확률과 가치를 평균 낸다.

    `critics`를 주면 가치는 그 모델들에서만 배운다. 보상이 다르게 학습한 모델의 가치는 뜻이 다르다.
    """
    out = [heads(t.policy, obs, mask) for t in teachers]
    probs = torch.stack([logits.softmax(-1) for logits, _ in out]).mean(0)
    # 막힌 행동은 새 모델과 같은 값(아주 큰 음수)으로 둔다
    logits = torch.where(mask, probs.clamp_min(1e-12).log(), out[0][0])
    values = [v for t, (_, v) in zip(teachers, out, strict=True) if not critics or t in critics]
    return logits, torch.stack(values).mean(0)


def distill(
    teachers,
    student,
    env,
    rounds: int,
    n_steps: int,
    epochs: int,
    batch: int,
    lr: float,
    critics=None,
):
    s = student.policy
    opt = torch.optim.Adam(s.parameters(), lr=lr, eps=1e-5)
    device = s.device
    env.reset()
    obs, mask = env.sim.reset_batch(None)
    for r in range(rounds):
        # 처음에는 원래 모델이, 갈수록 새 모델이 플레이한다
        lead = max(0.0, 1.0 - 2.0 * r / rounds)
        data = []
        with torch.no_grad():
            for _ in range(n_steps):
                o = torch.as_tensor(obs, device=device)
                m = torch.as_tensor(mask, device=device)
                logits, value = teach(teachers, o, m, critics)
                own = heads(s, o, m)[0]
                who = torch.rand(len(o), 1, device=device) < lead
                probs = torch.where(who, logits, own).softmax(-1)
                act = torch.multinomial(probs, 1).squeeze(-1).cpu().numpy()
                data.append((o, m, logits, value))
                obs, _, _, mask, _ = env.sim.step_batch(act.astype(np.int64))
        o, m, logits, value = (torch.cat(x) for x in zip(*data, strict=True))
        p = logits.softmax(-1)
        for g in opt.param_groups:
            g["lr"] = lr * (1.0 - 0.9 * r / rounds)
        for _ in range(epochs):
            for i in torch.randperm(len(o), device=device).split(batch):
                lg, v = heads(s, o[i], m[i])
                # 막힌 행동은 양쪽 확률이 0이라 더해지지 않는다
                kl = (p[i] * (logits[i] - lg)).sum(-1).mean()
                vf = (v - value[i]).square().mean()
                opt.zero_grad()
                (kl + 0.5 * vf).backward()
                opt.step()
        if r % max(1, rounds // 8) == 0 or r == rounds - 1:
            print(
                f"{(r + 1) * len(o):,}장면  행동 차이(KL) {kl:.4f}  가치 오차 {vf:.4f}", flush=True
            )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "teachers", nargs="+", help="runs/ 아래 이름. best.zip을 쓰고, 여럿이면 평균 낸다"
    )
    p.add_argument("--name", required=True, help="새 모델을 둘 runs/ 아래 이름")
    p.add_argument(
        "--critics", nargs="+", help="가치를 배울 모델. 이어서 쓸 보상과 같은 보상으로 학습한 것만"
    )
    p.add_argument("--net", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--value-net", type=int, nargs="+", help="가치망만 다르게 할 때")
    p.add_argument("--zoom", type=float)
    p.add_argument("--rounds", type=int, default=240)
    p.add_argument("--n-steps", type=int, default=32)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--damage-mult", type=float, default=3.0)
    p.add_argument("--late-start", type=float, nargs=2, default=(0.5, 0.1))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-episodes", type=int, default=256)
    args = p.parse_args()
    critics = args.critics or args.teachers
    if not set(critics) <= set(args.teachers):
        p.error("--critics는 원래 모델 가운데서 고른다")
    torch.set_num_threads(2)
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2))
    env = SimVecEnv(
        512,
        seed=args.seed * 100_000_000 + 50_000_000,
        damage_mult=args.damage_mult,
        late_start=tuple(args.late_start),
        threads=3,
    )
    teachers = [
        MaskablePPO.load(ROOT / "runs" / t / "best.zip", device="cuda") for t in args.teachers
    ]
    student = MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs(args.net, args.zoom, args.value_net),
        seed=args.seed,
        device="cuda",
    )
    n = sum(x.numel() for x in student.policy.parameters())
    print(f"{' + '.join(args.teachers)} → {args.name}: 은닉층 {args.net}, 파라미터 {n:,}개")
    distill(
        teachers,
        student,
        env,
        args.rounds,
        args.n_steps,
        args.epochs,
        args.batch_size,
        args.lr,
        critics=[t for t, name in zip(teachers, args.teachers, strict=True) if name in critics],
    )
    # 이어서 학습할 때 스텝 수가 원래 모델에서 이어지게 한다
    student.num_timesteps = max(t.num_timesteps for t in teachers)
    student.save(run / "best.zip")
    result = evaluate(
        model_policy(student), episodes=args.eval_episodes, damage_mult=args.damage_mult
    )
    show(args.name, result)
    (run / "distill.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
