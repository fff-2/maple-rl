"""시간 초과에 벌점을 준 모델들을 예전 모델과 견준다.

사용법: python experiments/probes/duel/stall.py <몫> <몫의 수>
"""

import sys

from duel import arena
from duel.export import load

R = "runs/duel/"
m = {
    "0.3": load(R + "stall03/last.pt"),
    "1.0": load(R + "stall10/last.pt"),
    "23.1억": load(R + "league_2311m.pt"),
    "7억": load(R + "league_700m.pt"),
}
pairs = [("1.0", "23.1억"), ("0.3", "23.1억"), ("1.0", "0.3"), ("1.0", "7억"), ("0.3", "7억")]
pairs += [("1.0", "1.0"), ("0.3", "0.3"), ("23.1억", "23.1억")]
part, parts = int(sys.argv[1]), int(sys.argv[2])
for a, b in pairs[part::parts]:
    r = arena.play(m[a], m[b], 8192, threads=3)
    print(f"{a} 대 {b}: {r['rate']:.1%} | 시간 초과 {r['timeouts'] / r['rounds']:.1%}")
