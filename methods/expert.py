"""미리 해 보고 고른 답을 정책에게 가르친다. 결과는 `train_ppo.py --resume`으로 이어서 학습할 수 있다.

1. 배우는 정책으로 여러 전투를 진행하며 장면을 모은다(DAgger). 처음 몇 묶음은 답대로 싸운다.
2. 장면마다 할 수 있는 행동을 하나씩 해 보고, 그 뒤 몇 초를 길잡이 정책대로 싸워 점수를 잰다(`VecSim.look_ahead`).
   난수를 새로 뽑아 재므로 앞으로 나올 패턴을 정책이 미리 알게 되지는 않는다.
3. 모은 장면 전체에서 점수가 높은 행동을 고르도록 배운다.

길잡이는 `--guide`로 고정하거나, `--live-guide`로 배우는 정책 자신을 쓴다. 자신을 쓰면 점수가 지금 실력을 그대로
반영하지만 예전 장면의 점수는 낡으므로 `--room`을 줄여 최근 것만 배운다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from core.gym_wrapper import SimVecEnv
from core.networks import policy_kwargs
from evaluate import evaluate, model_policy, score, show
from methods.taught import loss_of_score
from tools.export_actor import pack
from tools.grow import heads

ROOT = Path(__file__).resolve().parents[1]
HP = next(at for name, at, _ in maple_sim.obs_layout() if name == "hp_ratio")


def answers(scores: np.ndarray, usual: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """장면마다 (답, 행동마다 길잡이의 행동 `usual`보다 나은 점수에서 `margin`을 뺀 것).

    답은 `margin` 넘게 나은 행동이 있을 때만 길잡이와 다르다. 쓸 수 없는 행동의 점수는 -inf이고, 차이는 0으로 둔다.
    """
    row = np.arange(len(scores))
    gain = np.where(np.isfinite(scores), scores - scores[row, usual][:, None] - margin, -np.inf)
    gain[row, usual] = 0.0
    best = gain.argmax(1)
    answer = np.where(gain[row, best] > 0.0, best, usual)
    return answer, np.where(np.isfinite(gain), gain, 0.0)


class Notebook:
    """모은 장면. 가득 차면 오래된 것부터 덮어쓴다."""

    def __init__(self, room: int, size: int, actions: int, device) -> None:
        self.obs = torch.zeros(room, size, dtype=torch.float16, device=device)
        self.mask = torch.zeros(room, actions, dtype=torch.bool, device=device)
        self.gain = torch.zeros(room, actions, dtype=torch.float16, device=device)
        self.added = 0

    def __len__(self) -> int:
        return min(self.added, len(self.obs))

    def add(self, *rows) -> None:
        n = len(rows[0])
        at = torch.arange(self.added, self.added + n, device=self.obs.device) % len(self.obs)
        for mine, new in zip((self.obs, self.mask, self.gain), rows, strict=True):
            mine[at] = torch.as_tensor(new, device=mine.device).to(mine.dtype)
        self.added += n

    def save(self, path: Path) -> None:
        """다른 신경망에게 가르치거나 비교할 때 다시 쓴다."""
        n = len(self)
        rows = {"obs": self.obs, "mask": self.mask, "gain": self.gain}
        torch.save({k: v[:n].cpu().clone() for k, v in rows.items()}, path)

    @classmethod
    def open(cls, path: Path, device) -> Notebook:
        rows = torch.load(path)
        notes = cls(*rows["obs"].shape, rows["mask"].shape[1], device)
        notes.load(path)
        return notes

    def load(self, path: Path) -> None:
        rows = torch.load(path)
        self.add(*(rows[k] for k in ("obs", "mask", "gain")))

    def draw(self, n: int):
        i = torch.randint(len(self), (n,), device=self.obs.device)
        return self.obs[i].float(), self.mask[i], self.gain[i].float()


def choose(policy, obs, mask, sample: bool) -> np.ndarray:
    with torch.no_grad():
        o = torch.as_tensor(obs, device=policy.device)
        logits = heads(policy, o, torch.as_tensor(mask, device=policy.device))[0]
        act = torch.multinomial(logits.softmax(-1), 1)[:, 0] if sample else logits.argmax(1)
    return act.cpu().numpy()


def pick(free: np.ndarray, hp: np.ndarray, n: int, focus: float, rng) -> np.ndarray:
    """점수를 잴 전투. `focus`만큼은 HP가 가장 낮은 전투, 나머지는 아무 전투나 고른다.

    고칠 것이 위험한 때에 몰려 있어 같은 계산으로 더 많이 배운다. 멀쩡할 때의 실수도 있으므로 전부를 쓰지는 않는다.
    """
    n = min(n, len(free))
    order = rng.permutation(free)
    low = order[np.argsort(hp[order], kind="stable")][: round(n * focus)]
    rest = order[~np.isin(order, low)]
    return np.concatenate([low, rest[: n - len(low)]])


def collect(sim, student, guide, notes, obs, mask, args, rng, seed: int, follow: float):
    """전투를 진행하면서 스텝마다 전투 몇 개를 골라 답을 구한다. 그 가운데 `follow`만큼은 답대로 싸운다.

    아직 배우지 않은 장면이므로, 배우는 정책이 외운 것이 아니라 정말 배웠는지도 여기서 잰다.
    """
    file = pack([guide], args.job, args.damage_mult)
    ended, same, gain = [], [], []
    for t in range(args.rollout):
        # 할 수 있는 행동이 하나뿐인 장면은 배울 것이 없다
        free = np.flatnonzero(mask.sum(1) > 1)
        picked = pick(free, obs[:, HP], args.per_step, args.focus, rng)
        scores = sim.look_ahead(file, picked, args.depth, args.samples, seed + (t << 40))
        usual = choose(guide, obs[picked], mask[picked], sample=False)
        answer, gains = answers(scores, usual, args.margin)
        mine = choose(student, obs[picked], mask[picked], sample=False)
        row = np.arange(len(picked))
        same.append(np.mean(mine == answer))
        gain.append(np.mean(gains[row, mine]))
        notes.add(obs[picked], mask[picked], gains)
        act = choose(student, obs, mask, sample=True)
        lead = rng.random(len(picked)) < follow
        act[picked[lead]] = answer[lead]
        obs, _, _, mask, done = sim.step_batch(act.astype(np.int64))
        ended += done
    return ended, obs, mask, float(np.mean(same)), float(np.mean(gain))


def learn(policy, opt, notes, updates: int, batch: int) -> float:
    """배운 장면에서 길잡이보다 나은 점수의 평균"""
    policy.set_training_mode(True)
    losses = []
    for _ in range(updates):
        obs, mask, gain = notes.draw(batch)
        loss = loss_of_score(heads(policy, obs, mask)[0], gain)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
    policy.set_training_mode(False)
    return -torch.stack(losses).mean().item()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--name", required=True)
    p.add_argument("--guide", required=True, help="미리 해 볼 때 따를 모델 zip")
    p.add_argument("--live-guide", action="store_true", help="배우는 정책 자신을 길잡이로 쓴다")
    p.add_argument("--notes", nargs="+", default=[], help="같은 길잡이로 모아 둔 장면(notes.pt)")
    p.add_argument("--start", help="이어서 가르칠 모델 zip. 비우면 아무것도 모르는 정책")
    p.add_argument("--net", type=int, nargs="+", default=[512, 512, 512])
    p.add_argument("--job", default="basic")
    p.add_argument("--damage-mult", type=float, default=3.0)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--rollout", type=int, default=128, help="한 번에 진행하는 스텝 수")
    p.add_argument("--per-step", type=int, default=128, help="스텝마다 점수를 잴 전투 수")
    p.add_argument(
        "--focus", type=float, default=0.0, help="그중 HP가 가장 낮은 전투에서 고를 비율"
    )
    p.add_argument("--depth", type=int, default=45, help="내다보는 스텝 수. 15가 1초")
    p.add_argument("--samples", type=int, default=1, help="행동마다 해 보는 미래의 수")
    p.add_argument("--margin", type=float, default=0.0, help="이만큼은 나아야 길잡이와 다르게 한다")
    p.add_argument("--lead-rounds", type=int, default=5, help="답과 길잡이대로만 싸우는 묶음 수")
    p.add_argument("--follow", type=float, default=0.3, help="그 뒤로 답대로 싸우는 비율")
    p.add_argument("--room", type=int, default=3_000_000, help="기억해 둘 장면 수")
    p.add_argument(
        "--reuse", type=float, default=6.0, help="장면 하나를 배우는 평균 횟수. 크면 외워 버린다"
    )
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-4)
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
    guide = MaskablePPO("MlpPolicy", env, policy_kwargs=shape_of(args.guide), device=args.device)
    take_over(guide.policy, MaskablePPO.load(args.guide, device=args.device).policy)
    guide = guide.policy
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    rng = np.random.default_rng(args.seed)
    size, actions = env.observation_space.shape[0], env.action_space.n
    notes = Notebook(args.room, size, actions, args.device)
    for path in args.notes:
        notes.load(path)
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
            notes.save(run / "notes.pt")
            if score(result) > best:
                best = score(result)
                model.save(run / "best.zip")
        if r == args.rounds:
            break
        early = r < args.lead_rounds
        had = notes.added
        ended, obs, mask, fresh, gain = collect(
            env.sim,
            guide if early else policy,
            policy if args.live_guide else guide,
            notes,
            obs,
            mask,
            args,
            rng,
            (r + 1) << 52,
            follow=1.0 if early else args.follow,
        )
        updates = max(1, round((notes.added - had) * args.reuse / args.batch_size))
        known = learn(policy, opt, notes, updates, args.batch_size)
        won = np.mean([e["outcome"] == "clear" for e in ended]) if ended else float("nan")
        print(
            f"{r + 1:4d}  장면 {len(notes):,}  길잡이보다 {gain:+.3f}점 (배운 장면 {known:+.3f})"
            f"  답과 같음 {fresh:.0%}"
            f"  연습 전투 클리어 {won:.0%}",
            flush=True,
        )


def shape_of(path: str) -> dict:
    """저장된 모델과 같은 크기의 신경망을 만드는 인자."""
    old = MaskablePPO.load(path, device="cpu").policy
    return {"net_arch": old.net_arch, "activation_fn": old.activation_fn}


def take_over(new, old) -> None:
    """가중치를 옮긴다. 나중에 더한 관측(맨 뒤)은 0으로 시작해 처음에는 영향을 주지 않는다."""
    mine = new.state_dict()
    for key, value in old.state_dict().items():
        mine[key] = grow(value, mine[key].shape)
    new.load_state_dict(mine)


def grow(value: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """축마다 앞부분에 예전 값을 두고 늘어난 뒷부분은 0으로 채운다."""
    if value.shape == shape:
        return value
    wide = value.new_zeros(shape)
    wide[tuple(slice(n) for n in value.shape)] = value
    return wide


if __name__ == "__main__":
    main()
