"""AI가 상대를 더 늦게 보면 얼마나 약해지는지. 매우 어려움(11~15틱)의 같은 AI와 봇을 상대로 잰다.

사용법: python experiments/probes/duel/late_self.py runs/duel/league/last.pt [늦음...]
"""

import sys
from pathlib import Path

from maple_sim import duel_eval

from duel.export import read

me = read(Path(sys.argv[1]))
rounds, seed = 3000, 2_000_000_000
print("| 늦음 | 11~15틱의 자신 | Mix(20) | Jump(18) |\n|---|---|---|---|")
for late in [int(x) for x in sys.argv[2:]] or (11, 14, 16, 18, 20):
    # spread는 둘 모두에 더해진다
    own = duel_eval(me, me, rounds, late, 11, seed, threads=3, spread=4)["rate"]
    bots = [
        duel_eval(me, b, rounds, late, k, seed, threads=3, spread=4)["rate"]
        for b, k in (("Mix", 20), ("Jump", 18))
    ]
    print(
        f"| {late}~{late + 4} | " + " | ".join(f"{100 * r:.1f}%" for r in (own, *bots)) + " |",
        flush=True,
    )
