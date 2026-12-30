"""모델이 어디서 HP를 잃고 얼마나 공격하는지 잰다. 결과는 `experiments/data/analysis_<이름>.json`."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
LAYOUT = {name: (start, size) for name, start, size in maple_sim.obs_layout()}
EPISODES, SEED = 256, 2_000_000_000
STEPS_PER_SECOND = 15
FULL_DPS_SECONDS = 585  # 배율 1에서 쉬지 않고 때려 잡는 데 걸리는 시간


def analyze(name: str) -> dict:
    config = json.loads((ROOT / "runs" / name / "config.json").read_text())
    boss = json.loads((ROOT / "sim/data/boss_verus_hilla.json").read_text())
    patterns = [p["name"] for p in boss["patterns"]]
    model = MaskablePPO.load(ROOT / "runs" / name / "best.zip", device="cpu")
    sim = maple_sim.VecSim(
        EPISODES, seed=SEED, job=config["job"], damage_mult=config["damage_mult"]
    )
    col = {k: LAYOUT[k][0] for k in ("hp_ratio", "altar_active")}
    first, size = LAYOUT["boss_pattern"]

    obs, mask = sim.reset_batch(SEED)
    done = np.zeros(EPISODES, bool)
    actions, hits, lost_by_pattern = Counter(), Counter(), Counter()
    steps = guard_ready = altar_on = slow_steps = 0
    slow_damage = dealt = 0.0
    while not done.all():
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        live = np.flatnonzero(~done)
        steps += len(live)
        actions.update(action[live].tolist())
        guard_ready += int(mask[live, maple_sim.ACTIONS.index("Guard")].sum())
        altar_on += int((obs[live, col["altar_active"]] > 0.5).sum())
        before = obs[:, col["hp_ratio"]].copy()
        obs, _, _, mask, ended = sim.step_batch(np.asarray(action, np.int64))
        now = obs.copy()
        finished = {e["env"]: e for e in ended if not done[e["env"]]}
        for i, e in finished.items():
            now[i] = e["obs"]
            dealt += 1.0 - e["boss_hp"]
            done[i] = True
        for i in live:
            loss = float(before[i] - now[i, col["hp_ratio"]])
            if loss < 1e-4:
                continue
            row = now[i, first : first + size]
            lost_by_pattern[patterns[row.argmax()] if row.max() > 0.5 else "행동 없음"] += loss
            if loss < 0.02:  # 초당 10%짜리 지속 피해는 한 스텝에 0.7%
                slow_steps += 1
                slow_damage += loss
            else:  # 죽을 때는 남은 HP만큼만 줄어서 10% 단위로 올린다
                hits[f"{math.ceil((loss - 0.01) * 10) * 10}%"] += 1
    seconds = steps / STEPS_PER_SECOND
    per = lambda c: {k: round(v / EPISODES, 3) for k, v in c.most_common()}
    return {
        "run": name,
        "episodes": EPISODES,
        "seconds": seconds / EPISODES,
        "attack_efficiency": dealt / (seconds * config["damage_mult"] / FULL_DPS_SECONDS),
        "guard_ready_time": guard_ready / steps,
        "altar_time": altar_on / steps,
        "hits_per_battle": per(hits),
        "slow_damage_seconds": slow_steps / STEPS_PER_SECOND / EPISODES,
        "slow_damage_hp": slow_damage / EPISODES,
        "hp_lost_while_boss_does": per(lost_by_pattern),
        "action_share": {
            maple_sim.ACTIONS[a]: round(n / steps, 4) for a, n in actions.most_common()
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    for run in sys.argv[1:]:
        text = json.dumps(analyze(run), ensure_ascii=False, indent=1)
        (HERE / "data" / f"analysis_{run}.json").write_text(text + "\n")
        print(text)
