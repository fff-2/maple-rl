"""새 독 피해에서의 승률. 제단을 막은 경우도 함께 잰다. poison.py 모델 --n 512 --mist 0.3"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.grow import heads

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--n", type=int, default=512)
p.add_argument("--mist", type=float, nargs="+", default=[0.3])
p.add_argument("--seed", type=int, default=3_690_000_000)
a = p.parse_args()
torch.set_num_threads(1)
pol = MaskablePPO.load(a.model, device="cuda").policy
for m in a.mist:
    for block in (False, True):
        sim = maple_sim.VecSim(
            a.n,
            seed=a.seed,
            threads=3,
            damage_mult=1.5,
            random_threads=1.0,
            random_start=1.0,
            mist_damage=m,
            downed_damage=0.2,
            hit_damage=1.5,
        )
        obs, mask = sim.reset_batch(a.seed)
        ends = {}
        while len(ends) < a.n:
            mask = np.array(mask)
            if block:
                mask[:, 9] = False
            with torch.no_grad():
                act = heads(
                    pol, torch.as_tensor(obs, device="cuda"), torch.as_tensor(mask, device="cuda")
                )[0].argmax(1)
            obs, _, _, mask, done = sim.step_batch(act.cpu().numpy().astype(np.int64))
            for e in done:
                ends.setdefault(e["env"], e)
        won = np.array([e["outcome"] == "clear" for e in ends.values()])
        w = won.mean()
        pur = np.array([e["purifies"] for e in ends.values()])
        print(
            f"독 {m:.0%} 제단 {'막음' if block else '사용'}: {w:.1%}±{1.96 * (w * (1 - w) / a.n) ** 0.5:.1%}, 제단 {pur.mean():.2f}번, 이긴 판 중 제단 0번 {np.mean(pur[won] == 0):.0%}",
            flush=True,
        )
