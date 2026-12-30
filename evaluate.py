"""고정된 시드로 정책을 평가한다. 학습된 모델, 규칙 기반 봇, 무작위 정책을 같은 전투에서 비교한다."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from typing import Any

import maple_sim
import numpy as np

from core.memory import MemoryPPO, load_model, play

# 학습은 0부터 쓰므로 겹치지 않는 시드에서 평가한다
EVAL_SEED = 1_000_000_000

# 전투마다 세는 일. 회복을 배우는지는 보상이 아니라 이 값으로 판단한다
COUNTS = ("thread_hits", "purifies", "healed", "skulls_lost", "deaths")

Policy = Callable[[maple_sim.VecSim, np.ndarray, np.ndarray], np.ndarray]


def scripted(sim, obs, mask):
    return sim.scripted_actions()


def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda sim, obs, mask: np.where(mask, rng.random(mask.shape), -1.0).argmax(1)


def model_policy(model, deterministic: bool = True) -> Policy:
    if isinstance(model, MemoryPPO):
        return play(model, deterministic)
    # 새 관측과 새 행동은 맨 뒤에 붙으므로 예전 모델은 앞부분만 본다
    size, moves = model.observation_space.shape[0], model.action_space.n
    return lambda sim, obs, mask: model.predict(
        obs[:, :size], action_masks=mask[:, :moves], deterministic=deterministic
    )[0]


def evaluate(policy: Policy, episodes: int = 64, seed: int = EVAL_SEED, **sim_kwargs) -> dict:
    """시드마다 전투 한 번씩. 먼저 끝난 전투가 더 많이 세어지지 않게 첫 전투만 쓴다."""
    sim = maple_sim.VecSim(episodes, seed=seed, **sim_kwargs)
    obs, mask = sim.reset_batch(seed)
    returns = np.zeros(episodes)
    results: dict[int, dict[str, Any]] = {}
    while len(results) < episodes:
        obs, reward, _, mask, ended = sim.step_batch(np.asarray(policy(sim, obs, mask), np.int64))
        running = np.array([i not in results for i in range(episodes)])
        returns[running] += reward[running]
        for e in ended:
            results.setdefault(e["env"], e)
    rows = [results[i] for i in range(episodes)]
    clears = [r["seconds"] for r in rows if r["outcome"] == "clear"]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in COUNTS}
    return {
        "return": float(returns.mean()),
        "clear_rate": len(clears) / episodes,
        # 목숨을 회복 수단으로 쓰지 않고 이긴 비율과, 제단을 쓴 전투의 비율
        "clean_rate": float(np.mean([r["outcome"] == "clear" and r["deaths"] <= 1 for r in rows])),
        "altar_rate": float(np.mean([r["purifies"] > 0 for r in rows])),
        "clear_seconds": float(np.mean(clears)) if clears else None,
        "damage": float(np.mean([1.0 - r["boss_hp"] for r in rows])),
        "seconds": float(np.mean([r["seconds"] for r in rows])),
        "damage_std": float(np.std([r["boss_hp"] for r in rows])),
        "seconds_std": float(np.std([r["seconds"] for r in rows])),
        **mean,
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
    }


def lives_score(r: dict) -> tuple[float, float]:
    """목숨이 적은 전투를 이긴 비율(원래 배치와 무작위 배치의 평균). 같으면 제단을 쓴 비율."""
    both = r["few_lives"], r["few_random"]
    return sum(b["clear_rate"] for b in both) / 2, sum(b["altar_rate"] for b in both) / 2


def score(r: dict) -> tuple[float, float]:
    """모델끼리 비교하는 기준. 보상식이 바뀌어도 뜻이 같다."""
    return r["clear_rate"], r["damage"]


def clean_score(r: dict) -> tuple[float, float]:
    """한 번 이하로 죽고 이긴 비율. 같으면 클리어율."""
    return r["clean_rate"], r["clear_rate"]


def show(name: str, r: dict) -> None:
    clear = f"{r['clear_seconds']:.0f}초" if r["clear_seconds"] else "-"
    print(
        f"{name:<8} 보상 {r['return']:7.1f} | 클리어 {r['clear_rate']:4.0%} ({clear}) 사망 1번 이하 {r['clean_rate']:4.0%} | "
        f"깎은 HP {r['damage']:5.1%} | 생존 {r['seconds']:4.0f}초 | 실 {r['thread_hits']:.1f} "
        f"정화 {r['purifies']:.1f}(쓴 판 {r['altar_rate']:.0%}) 해골 손실 {r['skulls_lost']:.1f} "
        f"사망 {r['deaths']:.1f} | {r['outcomes']}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", help="모델 zip. 없으면 비교 기준만 잰다")
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--job", default="basic", help="직업 id (basic, adele)")
    p.add_argument("--damage-mult", type=float, default=1.0)
    args = p.parse_args()
    kw = {"episodes": args.episodes, "job": args.job, "damage_mult": args.damage_mult}
    show("무작위", evaluate(random_policy(), **kw))
    show("규칙 봇", evaluate(scripted, **kw))
    if args.model:
        show("모델", evaluate(model_policy(load_model(args.model, device="cpu")), **kw))


if __name__ == "__main__":
    main()
