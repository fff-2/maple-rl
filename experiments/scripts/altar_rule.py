"""학습된 모델에 "실을 맞고 제단으로 가서 해제한다"는 규칙을 덧씌워, 단순한 유도가 도움이 되는지 잰다.

사용법: python experiments/scripts/altar_rule.py <실험> <제단으로 갈 HP> <실을 맞으러 갈 HP>   (0이면 끔)
"""

import sys
from pathlib import Path

import maple_sim
import numpy as np
from sb3_contrib import MaskablePPO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluate import evaluate, model_policy, show

LEFT, RIGHT, DASH, INTERACT = 1, 2, 6, 9
AT = {name: start for name, start, _ in maple_sim.obs_layout()}


def with_rule(model, altar_hp: float, thread_hp: float):
    def policy(sim, obs, mask):
        def get(name, k=0):
            return obs[:, AT[name] + k]

        a = np.array(model_policy(model)(sim, obs, mask))
        up, rel, hp = get("altar_active") > 0.5, get("altar_rel_x"), get("hp_ratio")
        go = up & (hp < altar_hp)
        ahead = np.sign(get("player_facing")) == np.sign(rel)
        a = np.where(go, np.where(rel > 0, RIGHT, LEFT), a)
        a = np.where(go & mask[:, DASH] & ahead & (np.abs(rel) > 0.12), DASH, a)
        a = np.where(go & mask[:, INTERACT], INTERACT, a)
        # 촛불이 모자라고 초록 해골이 2개 이상이면 가장 가까운 실로 걸어간다
        thread = get("threads", 1)
        bait = (hp < thread_hp) & ~up & (get("threads") > 0.5) & (get("candle_ratio") < 0.99)
        bait &= (get("green_skulls") > 0.3) & (get("thread_immunity") <= 0)
        step = np.where(np.abs(thread) < 0.006, 0, np.where(thread > 0, RIGHT, LEFT))
        return np.where(bait, step, a)

    return policy


if __name__ == "__main__":
    name, altar_hp, thread_hp = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    model = MaskablePPO.load(ROOT / "runs" / name / "best.zip", device="cpu")
    rule = with_rule(model, altar_hp, thread_hp)
    show(" ".join(sys.argv[1:]), evaluate(rule, 256, seed=2_000_000_000, damage_mult=3.0))
