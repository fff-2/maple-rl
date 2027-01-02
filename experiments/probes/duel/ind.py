import sys

from duel import simple
from duel.export import load

for p in sys.argv[2:]:
    me = simple.player(load(p)["net"], "cuda")
    print(
        p,
        [
            round(simple.search(me, "cuda", 7, 512, 3000, s)["rate"], 3)
            for s in map(int, sys.argv[1].split(","))
        ],
        flush=True,
    )
