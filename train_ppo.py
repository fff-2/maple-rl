"""MaskablePPO 학습. 체크포인트, 고정 시드 평가, TensorBoard 기록을 남긴다."""

from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import time
from collections import deque
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecNormalize

from core.gym_wrapper import SimVecEnv, without_altar
from core.memory import MemoryPolicy, MemoryPPO, object_slots, play
from core.mirror import MirrorPPO
from core.networks import SUMMARIES, policy_kwargs
from evaluate import COUNTS, clean_score, evaluate, lives_score, model_policy, score, show
from methods.altar_rule import AltarRule
from methods.coach import GOAL, Coach, Teacher
from methods.expert import Notebook
from methods.focus import Focus
from methods.taught import GuidedPPO, TaughtPPO

ROOT = Path(__file__).parent


def commit(repo: Path) -> str:
    """어떤 코드와 시뮬레이터로 학습했는지 남긴다."""
    cmd = ["git", "-C", str(repo), "describe", "--always", "--dirty"]
    return subprocess.run(cmd, check=False, capture_output=True, text=True).stdout.strip()


class RewardScale(VecNormalize):
    """보상을 할인 합계의 표준편차로 나눈다. 크기를 모델 옆에 저장해, 이어서 학습할 때 처음부터 다시 재지 않는다."""

    # 기본값 10은 클리어 보상(약 80점)을 약 66점으로 자른다. 자르지 않도록 넉넉히 둔다
    CLIP = 100.0

    def __init__(self, env, gamma: float) -> None:
        super().__init__(env, norm_obs=False, gamma=gamma, clip_reward=self.CLIP)

    def save_scale(self, path: Path) -> None:
        r = self.ret_rms
        path.write_text(json.dumps({"mean": float(r.mean), "var": float(r.var), "count": r.count}))

    def load_scale(self, path: Path) -> None:
        for key, value in json.loads(path.read_text()).items():
            setattr(self.ret_rms, key, np.float64(value))

    def measure_scale(self, model, warm: int = 1000, steps: int = 1000) -> None:
        """저장된 크기가 없는 모델이면 직접 플레이해서 잰다. 할인 합계가 다 쌓일 때까지는 버린다."""
        obs = self.reset()
        done = np.ones(self.num_envs, bool)
        remember = play(model, deterministic=False) if isinstance(model, MemoryPPO) else None
        for i in range(warm + steps):
            if i == warm:
                self.ret_rms = RunningMeanStd(shape=())
            mask = np.stack(self.env_method("action_masks"))
            if remember:
                action = remember(None, obs, mask, done)
            else:
                action, _ = model.predict(obs, action_masks=mask, deterministic=False)
            obs, _, done, _ = self.step(action)


def rate(left: float, first: float, last: float, cosine: bool = False) -> float:
    """남은 비율이 `left`(1에서 0)일 때의 학습률."""
    if cosine:
        left = (1.0 - math.cos(math.pi * left)) / 2.0
    return last + (first - last) * left


class HeldRate:
    """마지막 난도에 닿을 때까지 가장 높은 학습률을 지키고, 그 뒤 남은 학습 동안 줄인다. 늦어도 절반부터는 줄인다."""

    def __init__(self, reached, first: float, last: float, cosine: bool = False) -> None:
        self.reached, self.first, self.last, self.cosine = reached, first, last, cosine
        self.start: float | None = None

    def __call__(self, left: float) -> float:
        if self.start is None and (left <= 0.5 or self.reached()):
            self.start = max(left, 1e-9)
        if self.start is None:
            return self.first
        return rate(min(left / self.start, 1.0), self.first, self.last, self.cosine)


def level(text: str) -> tuple[float, float, float]:
    mult, mist, downed = map(float, text.split(":"))
    return mult, mist, downed


class Curriculum(BaseCallback):
    """보스 HP가 적은 시점에서 시작해, 클리어가 늘면 시작 HP의 위쪽 끝을 100%까지 올린다."""

    STEP = 0.05
    TARGET = 0.5  # 후반 시작 전투의 클리어율이 이 이상이면 올린다
    BATTLES = 400  # 한 번 올린 뒤 이만큼 새로 보고 판단한다

    def __init__(self, sim, chance: float, min_hp: float, max_hp: float, skulls: int = 5) -> None:
        super().__init__()
        self.sim = sim
        self.skulls = skulls  # 이 해골 수로 시작한 전투만 센다
        self.chance, self.min_hp, self.max_hp = chance, min_hp, max_hp
        self.clears: deque[bool] = deque(maxlen=self.BATTLES)
        self.apply()

    def apply(self) -> None:
        self.sim.set_late_start(self.chance, self.min_hp, self.max_hp)

    def _on_step(self) -> bool:
        # 올리기 전에 시작한 쉬운 전투와, 불리하게 시작하는 연습(제단, 목숨, 다시 하기)은 세지 않는다
        self.clears.extend(
            r["outcome"] == "clear"
            for i in self.locals["infos"]
            if (r := i.get("result"))
            and r["altar_missing"] is None
            and r["few_skulls"] is None
            and r["retry"] is None
            and r["skulls"] == self.skulls
            and self.max_hp - self.STEP * 2 <= r["start_hp"] <= self.max_hp
        )
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("curriculum/max_hp", self.max_hp)
        if self.clears:
            self.logger.record("curriculum/clear_rate", np.mean(self.clears))
        full = len(self.clears) == self.BATTLES
        if full and np.mean(self.clears) >= self.TARGET and self.max_hp < 1.0:
            self.max_hp = min(self.max_hp + self.STEP, 1.0)
            self.clears.clear()
            self.apply()


class Levels(BaseCallback):
    """쉬운 난도부터 배우고, 보통 전투의 승률이 기준을 넘으면 다음 난도로 간다. 지난 난도도 조금 섞어 잊지 않게 한다."""

    BATTLES = 1000  # 한 번 올린 뒤 이만큼 새로 보고 판단한다

    def __init__(self, sim, levels, target: float, mix: float, skulls: int = 5) -> None:
        super().__init__()
        self.sim, self.levels, self.target, self.mix = sim, levels, target, mix
        self.skulls = skulls
        self.now = 0
        self.clears: deque[bool] = deque(maxlen=self.BATTLES)
        self.apply()

    def apply(self) -> None:
        past = self.levels[: self.now]
        weights = [self.mix / max(len(past), 1)] * len(past) + [1.0 - self.mix * bool(past)]
        self.sim.set_levels([(w, *x) for w, x in zip(weights, self.levels, strict=False)])

    def _on_step(self) -> bool:
        # 보스 HP 100%에서 시작한 보통 전투만 센다
        self.clears.extend(
            r["outcome"] == "clear"
            for i in self.locals["infos"]
            if (r := i.get("result"))
            and r["level"] == self.now
            and r["altar_missing"] is None
            and r["few_skulls"] is None
            and r["retry"] is None
            and r["skulls"] == self.skulls
            and r["start_hp"] == 1.0
        )
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("levels/now", self.now)
        if self.clears:
            self.logger.record("levels/clear_rate", np.mean(self.clears))
        full = len(self.clears) == self.BATTLES
        if full and np.mean(self.clears) >= self.target and self.now + 1 < len(self.levels):
            self.now += 1
            self.clears.clear()
            self.apply()


class AltarPractice(BaseCallback):
    """제단 연습에서 모자란 촛불 수를 0개부터 3개까지, 해제에 성공할 때마다 하나씩 늘린다."""

    LAST = 3
    TARGET = 0.4  # 지금 단계에서 제단을 해제한 비율이 이 이상이면 올린다
    BATTLES = 400

    def __init__(self, sim, chance: float) -> None:
        super().__init__()
        self.sim, self.chance, self.level = sim, chance, 0
        self.solved: deque[bool] = deque(maxlen=self.BATTLES)
        self.sim.set_altar_start(self.chance, self.level)

    def _on_step(self) -> bool:
        self.solved.extend(
            r["purifies"] > 0
            for i in self.locals["infos"]
            if (r := i.get("result")) and r["altar_missing"] == self.level
        )
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("altar/level", self.level)
        if self.solved:
            self.logger.record("altar/solved", np.mean(self.solved))
        full = len(self.solved) == self.BATTLES
        if full and np.mean(self.solved) >= self.TARGET and self.level < self.LAST:
            self.level += 1
            self.solved.clear()
            self.sim.set_altar_start(self.chance, self.level)


class FewLives(BaseCallback):
    """목숨 연습에서 해골을 2, 4, 5개로 늘린다. 많을수록 실에 더 맞아야 제단이 생긴다."""

    STAGES = (2, 4, 5)
    TARGET = 0.3  # 지금 단계에서 제단을 해제한 비율이 이 이상이면 올린다
    BATTLES = 400

    def __init__(self, sim, chance: float, stages: tuple[int, ...] = STAGES) -> None:
        super().__init__()
        self.STAGES = stages
        self.sim, self.chance, self.stage = sim, chance, 0
        self.solved = {s: deque(maxlen=self.BATTLES) for s in self.STAGES}
        self.cleared = {s: deque(maxlen=self.BATTLES) for s in self.STAGES}
        self.sim.set_few_skulls(self.chance, self.STAGES[0])

    def _on_step(self) -> bool:
        for i in self.locals["infos"]:
            if (r := i.get("result")) and r["few_skulls"]:
                self.solved[r["few_skulls"]].append(r["purifies"] > 0)
                self.cleared[r["few_skulls"]].append(r["outcome"] == "clear")
        return True

    def _on_rollout_end(self) -> None:
        now = self.STAGES[self.stage]
        self.logger.record("few/skulls", now)
        for s in self.STAGES:
            if self.solved[s]:
                self.logger.record(f"few/altar_{s}", np.mean(self.solved[s]))
                self.logger.record(f"few/clear_{s}", np.mean(self.cleared[s]))
        seen = self.solved[now]
        full = len(seen) == self.BATTLES
        if full and np.mean(seen) >= self.TARGET and self.stage + 1 < len(self.STAGES):
            self.stage += 1
            self.sim.set_few_skulls(self.chance, self.STAGES[self.stage])


class EntropyDecay(BaseCallback):
    """탐험을 권하는 보너스를 학습의 80%까지 일정하게 줄인다. 평가는 가장 확률이 높은 행동만 쓴다."""

    END = 0.8

    def __init__(self, first: float, last: float) -> None:
        super().__init__()
        self.start, self.last = first, last

    def now(self, done: float) -> float:
        return self.start + (self.last - self.start) * min(done / self.END, 1.0)

    def _on_training_start(self) -> None:
        self.first = self.num_timesteps

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        total = self.locals["total_timesteps"] - self.first
        self.model.ent_coef = self.now((self.num_timesteps - self.first) / total)
        self.logger.record("train/ent_coef", self.model.ent_coef)


class HealBonus(BaseCallback):
    """제단 회복의 추가 보상을 학습 후반에 0으로 줄인다. 일부러 다치고 회복하기만 반복하는 버릇이 남지 않게 한다."""

    HOLD, END = 0.4, 0.8  # 학습의 40%까지 유지하고 80%에서 0이 된다

    def __init__(self, sim, bonus: float) -> None:
        super().__init__()
        self.sim, self.bonus = sim, bonus

    def now(self, done: float) -> float:
        return self.bonus * float(np.clip((self.END - done) / (self.END - self.HOLD), 0.0, 1.0))

    def _on_training_start(self) -> None:
        self.first = self.num_timesteps

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        total = self.locals["total_timesteps"] - self.first
        bonus = self.now((self.num_timesteps - self.first) / total)
        self.sim.set_heal_bonus(bonus)
        self.logger.record("altar/bonus", bonus)


class Retry(BaseCallback):
    """죽은 장면을 다시 하는 비율을 학습 후반에 0으로 줄인다. 마지막은 보통 전투로만 배운다."""

    HOLD, END = 0.5, 0.8  # 학습의 50%까지 유지하고 80%에서 0이 된다

    def __init__(self, sim, share: float) -> None:
        super().__init__()
        self.sim, self.share = sim, share

    def now(self, done: float) -> float:
        left = (self.END - done) / (self.END - self.HOLD)
        return self.share * min(max(left, 0.0), 1.0)

    def _on_training_start(self) -> None:
        self.first = self.num_timesteps

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        total = self.locals["total_timesteps"] - self.first
        share = self.now((self.num_timesteps - self.first) / total)
        self.sim.set_retry_share(share)
        self.logger.record("retry/share", share)


def practice(r: dict) -> int | None:
    """제단이나 목숨 연습으로 시작한 전투면 그 단계."""
    return r["few_skulls"] if r["altar_missing"] is None else r["altar_missing"]


def longest(r: dict) -> tuple[float, float]:
    return r["seconds"], r["damage"]


class Progress(BaseCallback):
    """끝난 전투의 결과를 기록하고, 정해진 간격마다 평가해 모델을 저장한다."""

    def __init__(
        self,
        run: Path,
        eval_every: int,
        episodes: int,
        rank=score,
        lives=None,
        block_altar=False,
        scatter=False,
        **sim_kwargs,
    ) -> None:
        super().__init__()
        self.run, self.rank, self.lives = run, rank, lives
        self.eval_every = eval_every
        self.eval_kwargs = {"episodes": episodes, **sim_kwargs}
        self.block_altar, self.scatter = block_altar, scatter
        self.recent: deque[dict] = deque(maxlen=200)
        self.retries: deque[dict] = deque(maxlen=1000)
        self.next_eval = eval_every
        self.best = (-1.0, -1.0)

    def _on_training_start(self) -> None:
        # 이어서 학습하면 스텝 수가 0부터 시작하지 않는다
        self.next_eval = self.num_timesteps + self.eval_every

    def _on_step(self) -> bool:
        for i in self.locals["infos"]:
            if r := i.get("result"):
                (self.recent if r["retry"] is None else self.retries).append(r)
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("train/reward_scale", float(np.sqrt(self.training_env.ret_rms.var)))
        if self.recent:
            rec = self.logger.record
            rec("battle/clear_rate", np.mean([r["outcome"] == "clear" for r in self.recent]))
            rec("battle/damage", np.mean([1.0 - r["boss_hp"] for r in self.recent]))
            for key in ("seconds", *COUNTS):
                rec(f"battle/{key}", np.mean([r[key] for r in self.recent]))
            # 제단 연습에서 배운 것이 보통 전투로 옮겨 가는지 따로 본다
            normal = [r["purifies"] > 0 for r in self.recent if practice(r) is None]
            if normal:
                rec("altar/normal", np.mean(normal))
        if self.retries:
            self.logger.record("retry/survived", np.mean([not r["deaths"] for r in self.retries]))
            self.logger.record("retry/back", np.mean([r["retry"] for r in self.retries]))
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self.evaluate()

    def _on_training_end(self) -> None:
        self.evaluate()

    def policy(self):
        play = model_policy(self.model)
        if not self.block_altar:
            return play
        return lambda sim, obs, mask: play(sim, obs, without_altar(mask))

    def keep(self) -> None:
        self.model.save(self.run / "last.zip")
        self.training_env.save_scale(self.run / "scale.json")

    def evaluate(self) -> None:
        self.keep()  # 재는 동안 끊겨도 배운 것은 남는다
        result = evaluate(self.policy(), **self.eval_kwargs)
        for key in (
            "return",
            "clear_rate",
            "clean_rate",
            "altar_rate",
            "damage",
            "seconds",
            *COUNTS,
        ):
            self.logger.record(f"eval/{key}", result[key])
        show(f"{self.num_timesteps:,}", result)
        if self.lives:
            for name, share in (("few_lives", 0.0), ("few_random", 1.0)):
                few = evaluate(
                    self.policy(),
                    **self.eval_kwargs,
                    skulls=(1.0, self.lives),
                    random_threads=share,
                    random_start=share if self.scatter else 0.0,
                )
                show(f"해골 {self.lives}개{', 무작위 실' if share else ''}", few)
                for key in ("clear_rate", "altar_rate", "damage", "seconds", *COUNTS):
                    self.logger.record(f"{name}/{key}", few[key])
                result = {**result, name: few}
        with (self.run / "eval.jsonl").open("a") as f:
            f.write(json.dumps({"steps": self.num_timesteps, **result}, ensure_ascii=False) + "\n")
        self.keep()
        now = self.rank(result)
        if now > self.best:
            self.best = now
            self.model.save(self.run / "best.zip")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--name", default=time.strftime("%m%d_%H%M%S"), help="runs/ 아래 폴더 이름")
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--n-envs", type=int, default=512)
    p.add_argument("--n-steps", type=int, default=128, help="업데이트마다 환경당 스텝 수")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, help="학습률을 이 값까지 일정하게 줄인다")
    p.add_argument(
        "--lr-cosine",
        action="store_true",
        help="--lr-end까지 코사인 곡선으로 줄인다. 처음에는 높게 머물고 끝에서 천천히 멈춘다",
    )
    p.add_argument(
        "--lr-hold",
        action="store_true",
        help="--levels의 마지막 난도에 닿을 때까지(늦어도 절반까지) --lr을 지키고 그 뒤부터 줄인다",
    )
    p.add_argument(
        "--net", type=int, nargs="+", default=[256, 256], metavar="칸", help="은닉층 크기"
    )
    p.add_argument("--value-net", type=int, nargs="+", metavar="칸", help="가치망만 다르게 할 때")
    p.add_argument(
        "--memory", type=int, metavar="칸", help="GRU 기억의 크기. 주면 기억이 있는 정책을 쓴다"
    )
    p.add_argument(
        "--memory-apart",
        action="store_true",
        help="기억을 정책과 가치에 따로 두고, 은닉층에는 관측 그대로와 기억을 넣는다",
    )
    p.add_argument(
        "--summary",
        choices=list(SUMMARIES),
        help="관측에 붙일 요약. objects는 물체를 보는 얇은 트랜스포머, picture는 앞날을 그린 그림을 보는 CNN",
    )
    p.add_argument(
        "--objects",
        type=int,
        metavar="칸",
        help="실, 투사체 등을 하나씩 보는 트랜스포머의 크기. --memory와 함께 쓴다",
    )
    p.add_argument("--object-layers", type=int, default=1)
    p.add_argument("--zoom", type=float, help="0 근처를 이 배율로 확대한 관측을 함께 넣는다")
    p.add_argument("--ent-coef", type=float, default=0.008)
    p.add_argument("--ent-end", type=float, help="엔트로피 계수를 이 값까지 일정하게 줄인다")
    p.add_argument(
        "--gamma", type=float, default=0.999, help="1초가 15스텝. 0.999면 46초 뒤가 절반"
    )
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--job", default="basic", help="직업 id (basic, adele)")
    p.add_argument("--damage-mult", type=float, default=3.0, help="높을수록 쉽다")
    p.add_argument(
        "--late-wear",
        type=float,
        default=0.0,
        metavar="비율",
        help="후반 시작 가운데 해골, HP, 남은 시간도 싸워 온 것처럼 줄여 놓을 비율",
    )
    p.add_argument(
        "--late-altar",
        type=float,
        default=0.0,
        metavar="비율",
        help="--late-wear로 줄여 놓은 전투 가운데 빨간 해골과 촛불을 채워 곧 제단이 생기게 할 비율",
    )
    p.add_argument(
        "--late-start",
        type=float,
        nargs=2,
        default=(0.0, 1.0),
        metavar=("비율", "최저HP"),
        help="보스 HP가 줄어든 시점부터 시작하는 전투의 비율과 그때의 가장 낮은 HP",
    )
    p.add_argument(
        "--curriculum",
        type=float,
        metavar="최고HP",
        help="후반 시작의 HP 위쪽 끝을 이 값에서 시작해, 클리어가 늘면 100%%까지 올린다",
    )
    p.add_argument("--skull-lost", type=float, help="영구히 잃은 해골 하나의 보상. 비우면 기본값")
    p.add_argument("--killed", type=float, help="죽을 때마다 --skull-lost에 더하는 보상")
    p.add_argument(
        "--damage-reward", type=float, help="보스 HP 100%%를 깎는 데 주는 보상. 비우면 기본값 100"
    )
    p.add_argument(
        "--candle-progress",
        type=float,
        help="촛불을 다 켰을 때 나쁜 상태의 점수를 줄이는 비율(0~0.6). 비우면 기본값 0.6",
    )
    p.add_argument(
        "--late-scythe",
        type=float,
        default=0.0,
        metavar="비율",
        help="해골 2개로 후반에서 시작할 때 첫 낫까지 남은 시간도 고르게 뽑을 비율",
    )
    p.add_argument("--defeat", type=float, help="패배와 시간 초과의 보상. 비우면 기본값")
    p.add_argument("--hp-value", type=float, help="HP 100%%의 가치. 비우면 기본값")
    p.add_argument(
        "--retry-share",
        type=float,
        default=0.0,
        metavar="비율",
        help="죽은 장면을 5, 10, 20, 40초 전부터 다시 하는 데 쓸 스텝의 비율",
    )
    p.add_argument(
        "--focus-scenes",
        type=float,
        default=0.0,
        metavar="비율",
        help="TD-error로 고른, 예상보다 크게 나빠진 장면을 다시 하는 데 쓸 스텝의 비율",
    )
    p.add_argument(
        "--focus-starts",
        type=float,
        default=0.0,
        metavar="비율",
        help="TD-error가 큰 시작 조건(해골 수, 보스 HP)에서 시작할 전투의 비율. 나머지는 보스 HP 100%%에서 "
        "--two-lives의 비율만큼 해골 2개로 시작한다. 후반 시작과 단계 조절을 대신한다",
    )
    p.add_argument(
        "--focus-progress",
        action="store_true",
        help="시작 칸을 TD-error의 크기 대신 그 크기가 바뀌는 정도로 고른다",
    )
    p.add_argument(
        "--altar-start",
        type=float,
        default=0.0,
        metavar="비율",
        help="HP가 낮은 상태에서 시작하는 제단 연습 전투의 비율. 모자란 촛불 수를 점점 늘린다",
    )
    p.add_argument(
        "--few-lives",
        type=float,
        default=0.0,
        metavar="비율",
        help="해골이 적고 HP가 낮은 채로 시작하는 목숨 연습의 비율. 해골을 2, 4, 5개로 늘린다",
    )
    p.add_argument(
        "--two-lives",
        type=float,
        default=0.0,
        metavar="비율",
        help="연습이 아닌 전투 가운데 해골 2개, HP 100%%로 시작할 비율. 그 승률이 가장 높은 모델을 고른다",
    )
    p.add_argument(
        "--mid-skulls",
        type=float,
        default=0.0,
        metavar="비율",
        help="연습이 아닌 전투 가운데 해골 3개나 4개, HP 100%%로 시작할 비율",
    )
    p.add_argument(
        "--brink",
        type=float,
        default=0.0,
        metavar="비율",
        help="실에 맞고 죽어서 빨간 해골이 쌓인 상태로 시작할 비율. 나올 수 있는 초록, 빨강 조합을 섞는다",
    )
    p.add_argument(
        "--hurt",
        type=float,
        default=0.0,
        metavar="비율",
        help="연습이 아닌 전투 가운데 플레이어 HP 10~100%%에서 시작할 비율",
    )
    p.add_argument(
        "--goal-skulls",
        type=int,
        default=2,
        help="따로 재고 가장 높은 모델을 고를 시작 해골 수 (--two-lives를 쓸 때)",
    )
    p.add_argument(
        "--random-threads",
        type=float,
        default=0.0,
        metavar="비율",
        help="실 다발을 순서표 대신 무작위로 내릴 비율. 배치를 외우지 않게 한다",
    )
    p.add_argument(
        "--random-start",
        type=float,
        default=0.0,
        metavar="비율",
        help="플레이어와 보스를 무작위 자리에 놓고 시작할 비율. 한쪽 구석에 매이지 않게 한다",
    )
    p.add_argument(
        "--hit-damage",
        type=float,
        default=1.0,
        help="보스와 소환수의 공격, 투사체, 영혼 조각의 피해 배율 (웹의 익스트림은 1.5)",
    )
    p.add_argument(
        "--tough",
        type=float,
        nargs=2,
        default=(0.1, 0.1),
        metavar=("독", "잔영"),
        help="독 안개의 초당 피해와 쓰러진 잔영에 닿을 때의 피해(HP 비율). 학습과 평가에 모두 쓴다",
    )
    p.add_argument(
        "--levels",
        type=level,
        nargs="+",
        default=[],
        metavar="배율:독:잔영",
        help="쉬운 것부터 차례로 배울 난도. 평가는 --damage-mult와 --tough로 한다",
    )
    p.add_argument(
        "--block-altar",
        action="store_true",
        help="제단을 누를 수 없게 한다. 제단 없이도 이길 수 있는 전투인지 시험할 때 쓴다",
    )
    p.add_argument("--level-up", type=float, default=0.6, help="이 승률을 넘으면 다음 난도로 간다")
    p.add_argument("--level-mix", type=float, default=0.2, help="지난 난도의 전투를 섞을 비율")
    p.add_argument(
        "--mirror",
        action="store_true",
        help="겪은 장면을 좌우로 뒤집은 것도 함께 배운다. 실과 시작 자리가 모두 무작위일 때만 옳다",
    )
    p.add_argument(
        "--guide",
        type=float,
        default=0.0,
        metavar="세기",
        help="제단이 뜨면 가서 누르는 손 규칙을 처음에 섞는 세기 α",
    )
    p.add_argument(
        "--guide-hit",
        type=float,
        default=0.0,
        metavar="HP",
        help="규칙이 HP가 이보다 적을 때 일부러 실에 맞는 것까지 가르친다. 0이면 제단에 가는 것만",
    )
    p.add_argument(
        "--guide-lives",
        type=int,
        default=5,
        metavar="N",
        help="남은 해골이 N개 이하일 때만 일부러 맞는 것을 가르친다",
    )
    p.add_argument(
        "--guide-boss",
        type=float,
        default=0.0,
        metavar="HP",
        help="보스 HP가 이보다 많을 때만 일부러 맞는 것을 가르친다",
    )
    p.add_argument("--guide-until", type=float, default=0.2, help="α가 0이 되는 학습 지점")
    p.add_argument(
        "--clean", action="store_true", help="한 번 이하로 죽고 이긴 비율이 가장 높은 모델을 고른다"
    )
    p.add_argument(
        "--survive",
        type=float,
        metavar="점수",
        help="살아 있는 시간만 점수로 준다. 제한시간을 다 버티면 이 점수. 가장 오래 버틴 모델을 고른다",
    )
    p.add_argument(
        "--heal-bonus",
        type=float,
        help="제단으로 회복한 HP 100%%의 추가 보상. 학습의 80%%에서 0이 되게 줄인다",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda", help="환경이 적으면(32개 안팎) cpu가 나을 수 있다")
    p.add_argument("--torch-threads", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=100_000)
    p.add_argument("--eval-episodes", type=int, default=64)
    p.add_argument(
        "--guess",
        type=float,
        help="정책망에 after_* 칸을 감추고 그 값을 맞히는 보조 과제를 이 비중으로 함께 배운다. 0이면 감추기만 한다",
    )
    p.add_argument("--tutor", help="after_* 칸까지 보는 선생 zip. 선생의 행동 확률을 따라 배운다")
    p.add_argument("--tutor-coef", type=float, default=1.0, help="선생을 따르는 세기. 0까지 줄인다")
    p.add_argument("--tutor-until", type=float, default=0.7, help="학습의 이 지점에서 0이 된다")
    p.add_argument("--resume", help="이어서 학습할 모델 zip")
    p.add_argument(
        "--teach", metavar="장면", help="expert.py가 모은 notes.pt. 이 점수로 배우는 항을 섞는다"
    )
    p.add_argument("--teach-coef", type=float, default=1.0, help="섞는 세기 α")
    p.add_argument("--teach-end", type=float, help="α를 이 값까지 줄인다. 비우면 고정")
    p.add_argument("--teach-until", type=float, default=0.7, help="학습의 이 지점까지 줄인다")
    p.add_argument("--teach-batch", type=int, default=2048)
    p.add_argument(
        "--coach",
        type=int,
        default=0,
        metavar="N",
        help="N번 배울 때마다 위험한 장면을 미리 해 보고 찾은 더 나은 행동의 확률을 올린다(coach.py)",
    )
    p.add_argument("--coach-steps", type=int, default=100, help="그때마다 장면을 모으는 스텝 수")
    p.add_argument("--coach-hold", type=float, default=100.0, help="나머지 장면을 지키는 세기")
    p.add_argument("--value-warmup", type=int, default=0, help="처음 이만큼은 가치망만 배운다")
    args = p.parse_args()
    if args.objects and not args.memory:
        p.error("--objects에는 --memory가 필요하다")
    if args.summary and (args.memory or args.zoom):
        p.error("--summary는 --memory, --zoom과 함께 쓸 수 없다")
    if args.teach and (args.memory or not args.resume):
        p.error("--teach는 --resume과 함께, --memory 없이 쓴다")
    if args.guide and (args.memory or args.teach or not args.resume):
        p.error("--guide는 --resume과 함께, --memory와 --teach 없이 쓴다")
    if (args.focus_scenes or args.focus_starts) and args.memory:
        p.error("--focus-*는 --memory와 함께 쓸 수 없다")
    if args.mirror and (args.random_threads < 1.0 or args.random_start < 1.0):
        p.error("--mirror는 --random-threads 1 --random-start 1과 함께 쓴다")
    if args.tutor and args.guess is None:
        p.error("--tutor는 --guess와 함께 쓴다")
    if args.guess is not None and not (args.mirror and args.resume):
        p.error("--guess는 --mirror, --resume과 함께 쓴다")
    if args.mirror and (args.memory or args.teach or args.guide):
        p.error("--mirror는 --memory, --teach, --guide와 함께 쓸 수 없다")
    if (args.lr_cosine or args.lr_hold) and args.lr_end is None:
        p.error("--lr-cosine과 --lr-hold에는 --lr-end가 필요하다")
    if args.lr_hold and not args.levels:
        p.error("--lr-hold는 --levels와 함께 쓴다")
    if args.levels and args.heal_bonus:
        p.error("--levels는 --heal-bonus와 함께 쓸 수 없다")
    if args.focus_starts and (args.curriculum or args.late_start[0] or args.few_lives):
        p.error("--focus-starts는 --late-start, --curriculum, --few-lives를 대신한다")
    if args.coach and (args.memory or not args.resume):
        p.error("--coach는 --resume과 함께, --memory 없이 쓴다")
    if args.zoom and args.memory:
        p.error("--zoom은 --memory와 함께 쓸 수 없다")
    if args.seed and args.seed % 10 == 0:
        p.error("시드 10, 20, ...은 평가와 시험에 쓰는 전투와 겹친다")
    return args


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    run = ROOT / "runs" / args.name
    run.mkdir(parents=True)
    config = {**vars(args), "commit": commit(ROOT), "sim_commit": commit(ROOT / "sim")}
    (run / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))

    # 관측은 이미 정규화되어 있다. 보상만 크기를 맞춰 가치망 학습을 안정시킨다.
    battles = SimVecEnv(
        args.n_envs,
        seed=args.seed * 100_000_000,
        job=args.job,
        damage_mult=args.damage_mult,
        gamma=args.gamma,
        skull_lost=args.skull_lost,
        killed=args.killed,
        defeat=args.defeat,
        hp_value=args.hp_value,
        retry_share=args.retry_share,
        heal_bonus=args.heal_bonus,
        survive=args.survive,
        late_start=tuple(args.late_start),
        late_wear=args.late_wear,
        late_altar=args.late_altar,
        altar_start=(args.altar_start, 0),
        few_skulls=(args.few_lives, 2),
        skulls=(args.two_lives, 2),
        mid_skulls=args.mid_skulls,
        brink=args.brink,
        hurt=args.hurt,
        random_threads=args.random_threads,
        random_start=args.random_start,
        block_altar=args.block_altar,
        mist_damage=args.tough[0],
        downed_damage=args.tough[1],
        hit_damage=args.hit_damage,
        damage_reward=args.damage_reward,
        candle_progress=args.candle_progress,
        late_scythe=args.late_scythe,
    )
    env = RewardScale(battles, args.gamma)
    rank = (
        longest
        if args.survive
        else lives_score
        if args.two_lives
        else clean_score
        if args.clean
        else score
    )
    callbacks: list[BaseCallback] = [
        Progress(
            run,
            args.eval_every,
            args.eval_episodes,
            rank=rank,
            lives=args.goal_skulls if args.two_lives else None,
            block_altar=args.block_altar,
            scatter=args.random_start > 0,
            job=args.job,
            damage_mult=args.damage_mult,
            mist_damage=args.tough[0],
            downed_damage=args.tough[1],
            hit_damage=args.hit_damage,
        )
    ]
    if args.levels:
        skulls = 2 if args.two_lives == 1 else 5
        ladder = Levels(battles.sim, args.levels, args.level_up, args.level_mix, skulls)
        callbacks.append(ladder)
    if args.curriculum:
        skulls = 2 if args.two_lives == 1 else 5
        callbacks.append(Curriculum(battles.sim, *args.late_start, args.curriculum, skulls))
    if args.ent_end is not None:
        callbacks.append(EntropyDecay(args.ent_coef, args.ent_end))
    if args.heal_bonus:
        callbacks.append(HealBonus(battles.sim, args.heal_bonus))
    if args.retry_share:
        callbacks.append(Retry(battles.sim, args.retry_share))
    if args.focus_scenes or args.focus_starts:
        goal = {2: args.two_lives, 5: 1.0 - args.two_lives}
        callbacks.append(
            Focus(battles.sim, args.focus_scenes, args.focus_starts, goal, args.focus_progress)
        )
    if (
        args.altar_start and not args.focus_starts
    ):  # 시작 칸과 함께면 제단이 곧 뜨는 상태에만 머문다
        callbacks.append(AltarPractice(battles.sim, args.altar_start))
    if args.few_lives:
        # 목숨 2개로 이기는 것이 목표면 연습도 2개에 머문다
        stages = (2,) if args.two_lives else FewLives.STAGES
        callbacks.append(FewLives(battles.sim, args.few_lives, stages))
    if args.coach:
        goal = GOAL | {
            "damage_mult": args.damage_mult,
            "mist_damage": args.tough[0],
            "downed_damage": args.tough[1],
            "hit_damage": args.hit_damage,
            "gamma": args.gamma,
        }
        teacher = Teacher(1280, 256, args.seed * 100_000_000 + 80_000_000, threads=4, **goal)
        callbacks.append(Coach(teacher, args.coach, args.coach_steps, args.coach_hold))
    whole = 1.0  # 이번 학습을 시작할 때 SB3가 알려 주는 '남은 비율'

    held = None
    if args.lr_hold:
        top = len(args.levels) - 1
        held = HeldRate(lambda: ladder.now == top, args.lr, args.lr_end, args.lr_cosine)

    def falling_rate(left: float) -> float:
        left = min(left / whole, 1.0)
        return held(left) if held else rate(left, args.lr, args.lr_end, args.lr_cosine)

    hyper = {
        "n_steps": args.n_steps,
        "batch_size": args.batch_size,
        "n_epochs": args.epochs,
        "learning_rate": args.lr if args.lr_end is None else falling_rate,
        "ent_coef": args.ent_coef,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
    }
    common = {"tensorboard_log": str(run / "tb"), "device": args.device, "seed": args.seed}
    kind = (
        MemoryPPO
        if args.memory
        else TaughtPPO
        if args.teach
        else MirrorPPO
        if args.mirror
        else GuidedPPO
        if args.guide
        else MaskablePPO
    )
    if args.resume:
        model = kind.load(args.resume, env=env, **hyper, **common)
        # SB3는 예전에 학습한 스텝까지 합쳐서 센다
        whole = args.steps / (args.steps + model.num_timesteps)
        scale = Path(args.resume).with_name("scale.json")
        if scale.exists():
            env.load_scale(scale)
        else:
            env.measure_scale(model)
        print(f"보상 크기 {np.sqrt(env.ret_rms.var):.2f}")
        if args.guide:
            rule = AltarRule(
                go_hp=2.0,
                hit_below=args.guide_hit,
                free_hit=False,
                seek=8 if args.guide_hit else -1,
                lives=args.guide_lives,
                boss_above=args.guide_boss,
            )
            model.guide(rule, args.guide, args.guide_until)
        if args.teach:
            end = args.teach_coef if args.teach_end is None else args.teach_end
            notes = Notebook.open(args.teach, args.device)
            model.teach(
                notes,
                args.teach_coef,
                end,
                args.teach_until,
                args.value_warmup,
                args.teach_batch,
            )
            print(f"답이 있는 장면 {len(notes):,}개")
    else:
        policy = policy_kwargs(args.net, args.zoom, args.value_net, args.summary)
        if args.memory:
            policy |= {"memory": args.memory, "apart": args.memory_apart}
            if args.objects:
                policy["objects"] = {
                    "size": args.objects,
                    "layers": args.object_layers,
                    "slots": object_slots(maple_sim.obs_layout()),
                }
        name = MemoryPolicy if args.memory else "MlpPolicy"
        model = kind(name, env, policy_kwargs=policy, **hyper, **common)
    if args.mirror:
        model.use_mirror()
    if args.guess is not None:
        model.use_guess(args.guess)
    if args.tutor:
        tutor = MaskablePPO.load(args.tutor, device=args.device).policy
        model.use_tutor(tutor, args.tutor_coef, args.tutor_until)
    start = time.perf_counter()
    # 밖에서 끊으면(TERM) 지금까지 배운 것을 저장하고 끝낸다
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        model.learn(
            args.steps,
            callback=callbacks,
            reset_num_timesteps=not args.resume,
        )
    except KeyboardInterrupt:
        callbacks[0].keep()
        print(f"{model.num_timesteps:,}스텝에서 끊겨 저장했다 → {run}")
        return
    took = time.perf_counter() - start
    print(f"{args.steps:,}스텝, {took:.0f}초 ({args.steps / took:,.0f} SPS, 평가 포함) → {run}")


if __name__ == "__main__":
    main()
