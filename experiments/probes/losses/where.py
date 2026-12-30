"""맵의 어디에서 싸우는지, 제단을 쓰는지 잰다. 시작한 자리의 영향을 빼려고 처음 30초는 세지 않는다.

where.py runs/<이름>/last.zip --mult 3 --skulls 2 --threads 1 --start 1
"""

import argparse

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from core.mirror import Mirror
from tools.grow import heads

AT = {n: i for n, i, _ in maple_sim.obs_layout()}
SEED, SKIP = 3_450_000_000, 450


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--mult", type=float, default=1.5)
    p.add_argument("--skulls", type=int, default=5)
    p.add_argument("--threads", type=float, default=0.0, help="실을 무작위로 내릴 비율")
    p.add_argument("--start", type=float, default=0.0, help="무작위 자리에서 시작할 비율")
    p.add_argument("--mirror", action="store_true", help="좌우를 뒤집어 보고 뒤집어 움직인다")
    args = p.parse_args()
    torch.set_num_threads(1)
    policy = MaskablePPO.load(args.model, device="cuda").policy
    size = policy.observation_space.shape[0]
    flip = Mirror(size, "cuda") if args.mirror else None
    sim = maple_sim.VecSim(
        args.n,
        seed=SEED,
        damage_mult=args.mult,
        skulls=(1.0, args.skulls),
        random_threads=args.threads,
        random_start=args.start,
        threads=2,
    )
    obs, mask = sim.reset_batch(SEED)
    alive, ended, xs, gaps, step = np.ones(args.n, bool), {}, [], [], 0
    while alive.any():
        if step >= SKIP:
            xs.append((obs[alive, AT["player_x"]] + 1) * 896)
            gaps.append(np.abs(obs[alive, AT["boss_rel_x"]]) * 1792)
        with torch.no_grad():
            o, m = (torch.as_tensor(v, device="cuda") for v in (obs[:, :size], mask))
            if flip:
                o, m = flip.obs(o), flip.by_action(m)
            action = heads(policy, o, m)[0].argmax(1)
            action = (flip.action(action) if flip else action).cpu().numpy()
        obs, _, done, mask, results = sim.step_batch(action.astype(np.int64))
        for e in results:
            ended.setdefault(e["env"], e)
        alive &= ~done
        step += 1
    x = np.concatenate(xs)
    left, middle, right = (np.mean(v) for v in (x < 400, (x >= 400) & (x < 1392), x >= 1392))
    rows = list(ended.values())
    print(
        f"{args.model} {args.mult:g}배 해골 {args.skulls} 무작위 실 {args.threads:.0%} 시작 {args.start:.0%}: "
        f"왼쪽 {left:.0%} 가운데 {middle:.0%} 오른쪽 {right:.0%} 보스까지 {np.median(np.concatenate(gaps)):.0f}px | "
        f"승률 {np.mean([r['outcome'] == 'clear' for r in rows]):.1%} 깎은 HP {1 - np.mean([r['boss_hp'] for r in rows]):.0%} "
        f"제단 {np.mean([r['purifies'] for r in rows]):.2f}번, 쓴 판 {np.mean([r['purifies'] > 0 for r in rows]):.0%}"
    )


if __name__ == "__main__":
    main()
