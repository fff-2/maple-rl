"""되감을 구간을 고르는 신호마다, 그 구간을 고쳤을 때 생존율이 얼마나 오르는지 비교한다.

사용법: compare.py <cliff의 출력> <보상 크기(scale.json 분산의 제곱근)> <가치를 줄 모델 zip>
"""

import sys

import numpy as np
import torch
from sb3_contrib import MaskablePPO

STEPS, WINDOWS, LENGTH, OBS = 450, 15, 30, 407
GAMMA = 0.999

raw = np.fromfile(sys.argv[1], np.float32).reshape(-1, STEPS * (OBS + 2) + WINDOWS * 4)
n, row = len(raw), np.arange(len(raw))
scenes = raw[:, : STEPS * (OBS + 2)].reshape(n, STEPS, OBS + 2)
obs, reward, gain = scenes[..., :OBS], scenes[..., OBS], scenes[..., OBS + 1]
# 급락을 찾는 생존율(seen)과 효과를 재는 생존율(plain)은 서로 다른 표본이다
seen, plain, *fixed = np.moveaxis(raw[:, STEPS * (OBS + 2) :].reshape(n, WINDOWS, 4), 2, 0)
effect = np.mean(fixed, 0) - plain

policy = MaskablePPO.load(sys.argv[3], device="cpu").policy
with torch.no_grad():
    value = policy.predict_values(torch.as_tensor(obs.reshape(-1, OBS).copy())).numpy()
value = value.reshape(n, STEPS) * float(sys.argv[2])


def windows(x):
    return x.reshape(n, WINDOWS, LENGTH)


def change(x, end):
    """구간의 시작에서 다음 구간의 시작까지 바뀐 양"""
    return np.c_[x[:, 1:], end] - x


after = np.c_[value[:, 1:], np.zeros(n)]
error = reward + GAMMA * after - value
error[:, -1] += value[:, -1]  # 마지막 스텝은 죽음 자체라 가치를 잇지 않는다
signals = {
    "TD-error 합": windows(error).sum(-1),
    "가치 급락": change(value[:, ::LENGTH], value[:, -1]),
    "생존율 급락": change(seen, np.zeros(n)),
    "미리 해 보기의 이득": -windows(gain.clip(0)).sum(-1),
}
rng = np.random.default_rng(0)


def show(name, x):
    low, high = np.percentile(x[rng.integers(0, n, (4000, n))].mean(1), [2.5, 97.5])
    print(f"{name}: {x.mean():+.3f} [{low:+.3f}, {high:+.3f}]")


print(f"죽음 {n}번. 구간마다의 효과(죽기 30초 전부터):", effect.mean(0).round(2))
show("아무 구간", effect.mean(1))
for back in (2, 4, 6, 10, 20):
    show(f"{back}초 전 고정", effect[:, WINDOWS - back // 2])
for name, x in signals.items():
    show(name, effect[row, x.argmin(1)])
    show(f"{name}, 마지막 2초 제외", effect[row, x[:, :-1].argmin(1)])
at = signals["생존율 급락"][:, :-1].argmin(1)
show("그 구간에서 떨어진 생존율", plain[row, at] - plain[row, at + 1])
