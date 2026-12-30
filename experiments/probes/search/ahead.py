"""미리 해 보고 고르면 얼마나 이기는가. 언제 켤지를 바꿔 가며 같은 전투로 잰다. 증류로 얻을 수 있는 상한이다.

ahead.py runs/<이름>/last.zip --when red --n 64

행동마다 `--depth`스텝을 정책대로 싸워 보고, 멈춘 곳의 가치를 더한 점수가 정책의 행동보다 `--margin` 넘게 나을 때만 바꾼다.
난수는 새로 뽑으므로 앞으로 나올 패턴은 모른다.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.export_actor import pack
from tools.grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
GAMMA = 0.9995
NEAR = slice(AT["thread_danger"] + 14, AT["thread_danger"] + 19)  # 내 자리와 좌우 56px


def gate(when: str, obs: np.ndarray) -> np.ndarray:
    red = obs[:, AT["red_skulls"]] > 0
    low = obs[:, AT["hp_ratio"]] < 0.5
    thread = (obs[:, NEAR] > 0).any(1)
    return {
        "never": np.zeros(len(obs), bool),
        "red": red,
        "low": red | low,
        "thread": red | thread,
        "danger": red | low | thread,
        "always": np.ones(len(obs), bool),
    }[when]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--when", nargs="+", default=["never", "red"])
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--depth", type=int, default=45)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--margin", type=float, default=0.3)
    p.add_argument("--no-value", action="store_true", help="멈춘 곳의 가치를 더하지 않는다")
    p.add_argument("--mult", type=float, default=1.5)
    p.add_argument("--tough", type=float, nargs=2, default=(0.2, 0.2))
    p.add_argument(
        "--candle",
        type=float,
        default=0.6,
        help="상태 점수에서 촛불의 몫. 0이면 맞는 순간이 이득으로 보이지 않는다",
    )
    p.add_argument("--only", nargs="+", help="이 행동으로만 바꾼다")
    p.add_argument("--skip", nargs="+", default=[], help="이 행동으로는 바꾸지 않는다")
    p.add_argument("--seed", type=int, default=3_570_000_000)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--limit", type=float, default=600, help="이 초를 넘기면 끝난 판만 적는다")
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    size, n = policy.observation_space.shape[0], args.n
    unit = json.loads(Path(args.model).with_name("scale.json").read_text())["var"] ** 0.5
    actor = pack([policy], "basic", args.mult)
    policy.to("cuda")

    def think(obs, mask):
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            return heads(policy, o, m)[0].argmax(1).cpu().numpy()

    def value(obs):
        with torch.no_grad():
            parts = torch.as_tensor(obs[:, :size]).split(65536)
            return torch.cat([policy.predict_values(x.cuda())[:, 0].cpu() for x in parts]).numpy()

    names = maple_sim.ACTIONS
    allowed = np.array([(not args.only or a in args.only) and a not in args.skip for a in names])
    for when in args.when:
        kinds = Counter()
        sim = maple_sim.VecSim(
            n, seed=args.seed, damage_mult=args.mult, skulls=(1.0, 2), random_threads=1.0,
            random_start=1.0, threads=args.threads, mist_damage=args.tough[0],
            downed_damage=args.tough[1], gamma=GAMMA, skull_lost=-16.0, candle_progress=args.candle,
        )  # fmt: skip
        obs, mask = sim.reset_batch(args.seed)
        ends, start, step, asked, changed, seen = {}, time.time(), 0, 0, 0, 0
        while len(ends) < n and time.time() - start < args.limit:
            action = think(obs, mask)
            live = np.array([i not in ends for i in range(n)])
            at = np.flatnonzero(gate(when, obs) & live & (mask.sum(1) > 1))
            seen, asked = seen + live.sum(), asked + len(at)
            if len(at):
                seed = 1_000_003 * step
                if args.no_value:
                    among = np.tile(allowed, (len(at), 1))
                    among[np.arange(len(at)), action[at]] = True
                    scores = sim.look_ahead(actor, at, args.depth, args.samples, seed, among)
                else:
                    scores, who, last = sim.look_ahead_ends(
                        actor, at, args.depth, args.samples, seed
                    )
                    if len(who):
                        tail = value(last) * unit * GAMMA**args.depth / args.samples
                        np.add.at(scores, (who[:, 0], who[:, 1]), tail)
                row = np.arange(len(at))
                best = scores.argmax(1)
                better = scores[row, best] > scores[row, action[at]] + args.margin
                changed += better.sum()
                kinds.update(maple_sim.ACTIONS[b] for b in best[better])
                action[at[better]] = best[better]
            obs, _, _, mask, results = sim.step_batch(action.astype(np.int64))
            for e in results:
                ends.setdefault(e["env"], e)
            step += 1
        rows = list(ends.values())
        won = np.array([e["outcome"] == "clear" for e in rows])
        late = np.mean([e["outcome"] == "timeout" for e in rows])
        print(
            f"{when}: {len(rows)}/{n}판 승률 {won.mean():.1%}±{1.96 * (won.mean() * (1 - won.mean()) / len(rows)) ** 0.5:.1%}"
            f" 깎은 HP {1 - np.mean([e['boss_hp'] for e in rows]):.0%} 실 {np.mean([e['thread_hits'] for e in rows]):.1f}"
            f" 제단 {np.mean([e['purifies'] for e in rows]):.1f} 시간 초과 {late:.0%}"
            f" | 켠 비율 {asked / seen:.1%}, 바꾼 비율 {changed / max(asked, 1):.0%}, {time.time() - start:.0f}초"
            f" | 판당 바꾼 행동 { ({k: round(v / len(rows), 1) for k, v in kinds.most_common(6)}) }",
            flush=True,
        )


if __name__ == "__main__":
    main()
