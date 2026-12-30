"""위험한 장면에서 미리 해 보고 찾은 더 나은 행동을 정책에게 가르친다.

1. 지금 정책으로 여러 전투를 싸우며 위험한 장면을 고른다(빨간 해골, HP 50% 미만, 가까운 실).
2. 할 수 있는 행동마다 `--samples`번 앞을 해 보고, 정책의 행동보다 `--margin` 넘게 나은 것이 있으면
   그 둘만 새 난수로 `--check`번 다시 잰다. 고른 난수로 점수까지 매기면 운 좋은 행동을 가르치게 된다.
3. 다시 재도 나으면 그 행동을 고르게 하고, 나머지 장면에서는 원래 정책을 지키게 한다.

전투의 일부(`--lead`)는 고친 행동으로 싸운다. 고친 뒤에 만나는 장면도 배우기 위해서다.
무적기는 고치는 행동에서 뺀다. 3초만 보면 이득이지만 쿨타임 때문에 다음 위기에 못 쓰는 손해가 보이지 않는다.

나머지 장면이 조금만 바뀌어도 크게 지므로 답을 외우게 하지 않는다. 시도해 볼 만큼만 확률을 올리고 언제 쓸지는
PPO가 배우게 한다. `train_ppo.py --coach`가 학습 도중 이 과정을 되풀이한다(`Coach`).

    coach.py gather 모델.zip --out 장면.pt    장면을 모은다
    coach.py teach 모델.zip --notes 장면.pt --out 새모델.zip
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from core.mirror import Mirror
from tools.export_actor import pack
from tools.grow import heads

AT = {name: (at, n) for name, at, n in maple_sim.obs_layout()}
GUARD = maple_sim.ACTIONS.index("Guard")
PLAIN, KEEP, FIX = 0, 1, 2  # 위험하지 않은 장면, 위험하지만 고칠 것이 없는 장면, 고칠 장면


def danger(obs: np.ndarray) -> np.ndarray:
    """미리 해 볼 만한 장면인가."""

    def row(name: str, reach: int) -> np.ndarray:
        at, n = AT[name]
        return obs[:, at + n // 2 - reach : at + n // 2 + reach + 1]

    red = obs[:, AT["red_skulls"][0]] > 0
    low = obs[:, AT["hp_ratio"][0]] < 0.5
    ground = (row("thread_danger", 2) > 0).any(1)  # 좌우 56px
    air = (row("thread_near", 7) > 0).any(1)
    return red | low | ground | air


class Notes:
    """모은 장면. 종류마다 따로 뽑을 수 있게 번호를 나눠 둔다."""

    KEYS = ("obs", "mask", "kind", "usual", "better", "gain", "env")

    def __init__(self, device="cuda") -> None:
        self.device, self.parts = device, []

    def add(self, obs, mask, kind, usual, better, gain, env) -> None:
        rows = obs.astype(np.float16), mask, kind, usual, better, gain.astype(np.float32), env
        self.parts.append([torch.as_tensor(r) for r in rows])

    def rows(self) -> dict[str, torch.Tensor]:
        whole = [torch.cat(p) for p in zip(*self.parts, strict=True)]
        return dict(zip(self.KEYS, whole, strict=True))


class Teacher:
    def __init__(
        self,
        battles: int,
        lead: int,
        seed: int,
        depth: int = 45,
        samples: int = 2,
        check: int = 8,
        margin: float = 0.3,
        threads: int = 5,
        **sim_kwargs,
    ) -> None:
        self.sim = maple_sim.VecSim(battles, seed=seed, threads=threads, **sim_kwargs)
        self.obs, self.mask = self.sim.reset_batch(seed)
        self.lead, self.depth, self.samples = lead, depth, samples
        self.check, self.margin = check, margin
        self.rng, self.asked = np.random.default_rng(seed), 0

    def look(self, actor: bytes, at: np.ndarray, usual: np.ndarray):
        """(더 나은 행동, 그 이득). 고칠 것이 없으면 이득은 0이고 행동은 정책의 것이다."""
        row = np.arange(len(at))
        self.asked += 1
        seed = self.asked << 32
        may = np.ones((len(at), maple_sim.NUM_ACTIONS), bool)
        may[:, GUARD] = usual == GUARD
        first = self.sim.look_ahead(actor, at, self.depth, self.samples, seed, may)
        best = first.argmax(1)
        found = np.flatnonzero(first[row, best] > first[row, usual] + self.margin)
        better, gain = usual.copy(), np.zeros(len(at))
        if len(found):
            among = np.zeros((len(found), first.shape[1]), bool)
            among[np.arange(len(found)), best[found]] = True
            among[np.arange(len(found)), usual[found]] = True
            again = self.sim.look_ahead(
                actor, at[found], self.depth, self.check, seed + (1 << 31), among
            )
            line = np.arange(len(found))
            more = again[line, best[found]] - again[line, usual[found]]
            sure = more > self.margin
            better[found[sure]], gain[found[sure]] = best[found[sure]], more[sure]
        return better, gain, len(found)

    def gather(self, policy, notes: Notes, steps: int, each: int, plain: int) -> dict:
        """`steps`만큼 싸우며 스텝마다 고친 행동으로 싸우는 전투의 위험한 장면 전부와, 나머지 전투에서 `each`개를 잰다."""
        actor = pack([policy], "basic", 1.5)
        policy.to("cuda")
        size, n = policy.observation_space.shape[0], len(self.obs)
        ended, looked, tried, fixed = [], 0, 0, 0
        for _ in range(steps):
            with torch.no_grad():
                o = torch.as_tensor(self.obs[:, :size], device="cuda")
                m = torch.as_tensor(self.mask, device="cuda")
                act = heads(policy, o, m)[0].argmax(1).cpu().numpy()
            if each or plain:
                free = self.mask.sum(1) > 1
                risky = danger(self.obs) & free
                mine = np.flatnonzero(risky[: self.lead])
                rest = self.lead + np.flatnonzero(risky[self.lead :])
                rest = self.rng.choice(rest, min(each, len(rest)), replace=False)
                at = np.concatenate([mine, rest])
                usual = act[at].copy()
                better, gain, found = self.look(actor, at, usual)
                kind = np.where(better != usual, FIX, KEEP)
                calm = np.flatnonzero(free & ~risky)
                calm = self.rng.choice(calm, min(plain, len(calm)), replace=False)
                every = np.concatenate([at, calm])
                none = np.zeros(len(calm))
                notes.add(
                    self.obs[every, :size],
                    self.mask[every],
                    np.concatenate([kind, none + PLAIN]).astype(np.int8),
                    act[every].copy(),
                    np.concatenate([better, act[calm]]),
                    np.concatenate([gain, none]),
                    every,
                )
                act[mine] = better[: len(mine)]
                looked, tried, fixed = looked + len(at), tried + found, fixed + (kind == FIX).sum()
            self.obs, _, _, self.mask, done = self.sim.step_batch(act.astype(np.int64))
            ended += [(e["env"] < self.lead, e["outcome"] == "clear") for e in done]
        assert n == len(self.obs)
        return {"looked": looked, "tried": tried, "fixed": int(fixed), "ended": ended}


def targets(old: torch.Tensor, usual, better, gain, weight: float, heat: float) -> torch.Tensor:
    """고칠 장면의 목표 확률. 원래 확률에 (더 나은 행동, 원래 행동)의 부드러운 선택을 섞는다."""
    pick = torch.sigmoid(gain.clamp(max=3.0) / heat)[:, None]
    pair = torch.zeros_like(old).scatter_(1, better[:, None], pick)
    pair.scatter_add_(1, usual[:, None], 1.0 - pick)
    return (1.0 - weight) * old + weight * pair


def teach(policy, rows, passes: float, batch: int, lr: float, hold: float, weight=0.9, heat=0.5):
    """고칠 장면을 `passes`번씩 배운다. `hold`는 나머지 장면에서 원래 정책을 지키는 세기."""
    old = copy.deepcopy(policy).requires_grad_(False)
    params = [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]
    opt = torch.optim.Adam(params, lr=lr, eps=1e-5)
    flip = Mirror(rows["obs"].shape[1], policy.device)
    fix = torch.nonzero(rows["kind"] == FIX)[:, 0]
    keep = torch.nonzero(rows["kind"] != FIX)[:, 0]
    part = batch // 4
    logs = []
    for _ in range(max(1, round(len(fix) * passes / part))):
        a = fix[torch.randint(len(fix), (part,), device=fix.device)]
        b = keep[torch.randint(len(keep), (batch - part,), device=keep.device)]
        at = torch.cat([a, b])
        obs, mask = rows["obs"][at].float(), rows["mask"][at]
        usual, better = rows["usual"][at[:part]], rows["better"][at[:part]]
        turn = torch.rand(len(at), device=at.device) < 0.5
        obs = torch.where(turn[:, None], flip.obs(obs), obs)
        mask = torch.where(turn[:, None], flip.by_action(mask), mask)
        usual = torch.where(turn[:part], flip.action(usual), usual)
        better = torch.where(turn[:part], flip.action(better), better)
        with torch.no_grad():
            goal = heads(old, obs, mask)[0].softmax(-1)
            goal[:part] = targets(goal[:part], usual, better, rows["gain"][at[:part]], weight, heat)
        logp = heads(policy, obs, mask)[0].clamp_min(-50.0)
        kl = (goal * (goal.clamp_min(1e-12).log() - logp)).sum(1)
        loss = kl[:part].mean() + hold * kl[part:].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        logs.append(torch.stack([kl[:part].mean(), kl[part:].mean()]).detach())
    return torch.stack(logs)


def check(policy, rows, name: str) -> str:
    """배우지 않은 장면에서 고친 행동을 고르는 비율과, 고칠 것이 없는데 행동이 바뀐 비율."""
    with torch.no_grad():
        parts = zip(rows["obs"].split(16384), rows["mask"].split(16384), strict=True)
        act = torch.cat([heads(policy, o.float(), m)[0].argmax(1) for o, m in parts])
    kind, same = rows["kind"], act == rows["usual"]
    fix = kind == FIX
    took = act[fix] == rows["better"][fix]
    worth = rows["gain"][fix]
    return (
        f"{name}: 고친 행동을 고름 {took.float().mean():.1%} (이득으로는 {(took * worth).sum() / worth.sum():.1%}),"
        f" 원래 행동 {same[fix].float().mean():.1%} | 바뀜: 위험 {1 - same[kind == KEEP].float().mean():.2%},"
        f" 평소 {1 - same[kind == PLAIN].float().mean():.2%}"
    )


def split(rows, share: float = 0.1):
    """전투를 나눠 배우는 장면과 확인하는 장면을 가른다."""
    test = rows["env"] % round(1 / share) == 0
    return {k: v[~test] for k, v in rows.items()}, {k: v[test] for k, v in rows.items()}


class Coach(BaseCallback):
    """PPO가 `every`번 배울 때마다 새 장면을 모아 가르친다. 최근 `room`번 모은 것만 쓴다."""

    def __init__(
        self, teacher: Teacher, every: int, steps: int, hold: float, room: int = 8
    ) -> None:
        super().__init__()
        self.teacher, self.every, self.steps = teacher, every, steps
        self.hold, self.room = hold, room
        self.notes, self.rounds = Notes(), -1

    def _on_step(self) -> bool:
        return True

    def _on_rollout_start(self) -> None:
        self.rounds += 1
        if self.rounds % self.every:
            return
        policy, start = self.model.policy, time.time()
        if self.rounds == 0:  # 전투의 처음부터 끝까지 고르게 만나도록 먼저 싸워 둔다
            self.teacher.gather(policy, self.notes, 3000, 0, 0)
        fresh = Notes()
        got = self.teacher.gather(policy, fresh, self.steps, 160, 160)
        self.notes.parts = [*self.notes.parts, *fresh.parts][-self.room * self.steps :]
        rows = {k: v.to(policy.device) for k, v in self.notes.rows().items()}
        if not (rows["kind"] == FIX).any():
            return
        logs = teach(policy, rows, 3, 8192, 3e-4, self.hold)
        note = self.logger.record
        note("coach/fixed", got["fixed"] / max(got["looked"], 1))
        note("coach/kl_fix", logs[:, 0].mean().item())
        note("coach/kl_rest", logs[-1, 1].item())
        note("coach/seconds", time.time() - start)
        policy.set_training_mode(False)


GOAL = {
    "damage_mult": 1.5,
    "skulls": (1.0, 2),
    "random_threads": 1.0,
    "random_start": 1.0,
    "mist_damage": 0.2,
    "downed_damage": 0.2,
    "gamma": 0.9995,
    "skull_lost": -16.0,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=["gather", "teach"])
    p.add_argument("model")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--notes", type=Path, nargs="+")
    p.add_argument("--battles", type=int, default=1280)
    p.add_argument("--lead", type=int, default=256)
    p.add_argument("--warm", type=int, default=3000, help="재기 전에 정책대로만 싸우는 스텝 수")
    p.add_argument("--minutes", type=float, default=5)
    p.add_argument("--each", type=int, default=160)
    p.add_argument("--plain", type=int, default=160)
    p.add_argument("--seed", type=int, default=9_100_000_000)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--passes", type=float, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--hold", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = MaskablePPO.load(args.model, device="cuda")
    policy = model.policy
    policy.set_training_mode(False)
    if args.what == "gather":
        teacher = Teacher(args.battles, args.lead, args.seed, threads=args.threads, **GOAL)
        notes, start = Notes(), time.time()
        teacher.gather(policy, notes, args.warm, 0, 0)
        print(f"준비 {time.time() - start:.0f}초", flush=True)
        start, ended = time.time(), []
        total = np.zeros(3, int)
        while time.time() - start < 60 * args.minutes:
            r = teacher.gather(policy, notes, 50, args.each, args.plain)
            ended += r["ended"]
            total += [r["looked"], r["tried"], r["fixed"]]
        took = time.time() - start
        won = [np.mean([w for led, w in ended if led == who] or [np.nan]) for who in (True, False)]
        torch.save(notes.rows(), args.out)
        print(
            f"{took:.0f}초, 잰 장면 {total[0]:,} (초당 {total[0] / took:.0f}), 다시 잰 {total[1]:,},"
            f" 고칠 장면 {total[2]:,}, 끝난 전투 {len(ended)}, 이긴 비율 고침 {won[0]:.0%} 그대로 {won[1]:.0%}"
        )
        return
    parts = [torch.load(f) for f in args.notes]
    rows = {k: torch.cat([q[k] for q in parts]).to("cuda") for k in Notes.KEYS}
    learn, test = split(rows)
    print(check(policy, test, "배우기 전"))
    logs = teach(policy, learn, args.passes, args.batch, args.lr, args.hold)
    k = max(len(logs) // 5, 1)
    print(
        f"업데이트 {len(logs)}번, KL 고칠 장면 {logs[:k, 0].mean():.3f} → {logs[-k:, 0].mean():.3f}, 나머지 {logs[-k:, 1].mean():.4f}"
    )
    print(check(policy, learn, "배운 장면"))
    print(check(policy, test, "안 배운 장면"))
    model.save(args.out)


if __name__ == "__main__":
    main()
