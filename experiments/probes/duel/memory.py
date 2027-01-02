"""GRU를 붙인 모델과 붙이지 않은 모델을 견준다. `기억 끔`은 출력이 기억에서 읽는 가중치를 0으로 둔 것이다.

사용법: python experiments/probes/duel/memory.py <몫> <몫의 수>
"""

import sys

from duel import arena
from duel.export import load

R = "runs/duel/"
g, m, b = load(R + "gru_mem/last.pt"), load(R + "gru_mem_mlp/last.pt"), load(R + "league_2110m.pt")
h = load(R + "league_hunt39/last.pt")
off = {**g, "net": {k: v.clone() for k, v in g["net"].items()}}
off["net"]["pi.head.0.weight"][:, 256:] = 0
pairs = [
    ("GRU 대 비교용", g, m),
    ("GRU 대 21.1억", g, b),
    ("비교용 대 21.1억", m, b),
    ("GRU 대 기억 끔", g, off),
    ("기억 끔 대 21.1억", off, b),
    ("GRU 자기끼리", g, g),
    ("비교용 자기끼리", m, m),
    ("GRU 대 사냥꾼 hunt39", g, h),
    ("비교용 대 사냥꾼 hunt39", m, h),
]
part, parts = int(sys.argv[1]), int(sys.argv[2])
for name, x, y in pairs[part::parts]:
    r = arena.play(x, y, 8192, threads=3)
    each = " ".join(f"{v:.1%}" for v in r["by_round"])
    gap = f"{100 * r['gap']:+.1f}±{100 * r['gap_error']:.1f}"
    print(f"{name}: {r['rate']:.1%} | {each} | {gap} | 시간 초과 {r['timeouts'] / r['rounds']:.1%}")
