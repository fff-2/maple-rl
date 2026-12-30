"""처음부터 AI가 싸우는 전투에서, 남은 시간마다 예상 승률과 실제 승률을 비교한다.

win_chance_fresh.py 모델.zip 승률.bin --damage-mult 1.1 --seed 13000000000
"""

import argparse
import json
import struct
from pathlib import Path

import maple_sim
import numpy as np
import torch
from sb3_contrib import MaskablePPO

from tools.win_chance import WinNet, inputs, play

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("win")
p.add_argument("--damage-mult", type=float, default=1.1)
p.add_argument("--n", type=int, default=1024, help="하드와 익스트림을 합친 판 수")
p.add_argument("--seed", type=int, default=13_000_000_000)
p.add_argument("--threads", type=int, default=6)
args = p.parse_args()
torch.set_num_threads(1)

raw = Path(args.win).read_bytes()
size = struct.unpack("<I", raw[4:8])[0]
head = json.loads(raw[8 : 8 + size])
weights = np.frombuffer(raw[8 + size :], "<f2").astype(np.float32)
net, at = WinNet(head["nets"][0]), 0
for layer in net.layers:
    for t in (layer.weight, layer.bias):
        t.data = torch.tensor(weights[at : at + t.numel()].reshape(t.shape))
        at += t.numel()
assert at == len(weights), "신경망이 하나인 파일만 읽는다"
net.cuda()

policy = MaskablePPO.load(args.model, device="cuda").policy
d = play(policy, args.n, args.seed, 60, args.threads, {}, 0.0, [(args.damage_mult, 1.0)])
with torch.no_grad():
    guess = net(inputs(d, "cuda")[0]).sigmoid().cpu().numpy()
time_at = next(i for n, i, _ in maple_sim.obs_layout() if n == "time_left")
left, won = d["obs"][:, time_at].astype(float) * 600, d["won"]
for ext, name in enumerate(("하드", "익스트림")):
    here = d["extra"][:, 0] == ext
    first = np.unique(d["battle"][here], return_index=True)[1]
    print(f"{args.damage_mult}배 {name}: 실제 승률 {won[here][first].mean():.1%} ({len(first)}판)")
    for low, high in ((590, 601), (400, 590), (200, 400), (100, 200), (50, 100), (0, 50)):
        m = here & (left >= low) & (left < high)
        if m.any():
            print(f"  {low}~{high}초 남음: 예상 {guess[m].mean():.1%}, 실제 {won[m].mean():.1%}")
