from pathlib import Path

from maple_sim import duel_eval

from duel.export import read

me = read(Path("runs/duel/league_700m.pt"))
old = {n: read(Path(f"runs/duel/league_{n}.pt")) for n in ("400m", "550m")}
foes = [("Mix", "Mix", 20), ("Jump", "Jump", 18), ("Heavy", "Heavy", 18)] + [
    (k, v, 15) for k, v in old.items()
]
print("늦음", *[f[0] for f in foes], "| 행동 비율(Mix)")
for late, sp in ((11, 0), (13, 0), (15, 0), (16, 0), (18, 0), (11, 4), (14, 4)):
    r = [duel_eval(me, f[1], 2048, late, f[2], 1_000_000_000, threads=8, spread=sp) for f in foes]
    print(
        f"{late}+{sp}",
        *["%.1f" % (100 * x["rate"]) for x in r],
        "|",
        [round(100 * a, 1) for a in r[0]["actions_a"]],
        flush=True,
    )
