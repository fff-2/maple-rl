"""대전 AI의 합격표. 정식 시작, 확률대로 뽑기, 자리 교대, 무승부 0.5로 잰다.

사용법: python -m duel.evaluate runs/duel/main/last.pt --past runs/duel/main/snaps/*.pt
        --hunters runs/duel/hunt_a/last.pt runs/duel/hunt_b/last.pt --rounds 2048
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from duel.export import constant, load, read, rules_of
from duel.memory import MARK

# 학습에 쓰지 않는 시드
EVAL_SEED = 1_000_000_000
LATE = 15
# 모두 쓰면 1.3배쯤 빠를 뿐 CPU를 꽉 채운다
THREADS = 6
STYLES = ["Rush", "Mash", "Blind", "Poke", "Jump", "Turtle", "Counter", "Whiff", "Heavy"]
STYLES += ["Flee", "Wall", "Charge"]
TAPS = ["Tap6", "Tap12"]

# 뽑은 파일, 봇의 이름, 뽑을 수 없는 GRU 모델(학습이 저장한 것 그대로)
Player = bytes | str | dict
# play(a, b, late_b, shift) -> duel_eval의 결과
Play = Callable[..., dict]


@dataclass
class Row:
    name: str
    value: float
    low: float | None = None
    high: float | None = None
    error: float | None = None  # 95% 오차

    @property
    def ok(self) -> bool:
        low = self.low is None or self.value >= self.low
        return low and (self.high is None or self.value <= self.high)

    def show(self) -> str:
        goal = " ".join(
            f"{100 * v:.0f}% {word}"
            for v, word in ((self.low, "이상"), (self.high, "이하"))
            if v is not None
        )
        error = "" if self.error is None else f"±{100 * self.error:.1f}"
        result = "" if not goal else "합격" if self.ok else "불합격"
        return f"| {self.name} | {100 * self.value:.1f}% {error} | {goal} | {result} |"


def score(r: dict) -> float:
    return (r["wins"] + 0.5 * r["draws"]) / rounds_of(r)


def rounds_of(r: dict) -> int:
    return r["wins"] + r["draws"] + r["losses"]


def against(name: str, r: dict, low: float | None = None, high: float | None = None) -> Row:
    p, n = score(r), rounds_of(r)
    return Row(name, p, low, high, 1.96 * math.sqrt(p * (1 - p) / n))


def player(rounds: int, seed: int = EVAL_SEED) -> Play:
    from maple_sim import duel_eval

    def play(a: Player, b: Player, late_b: int = LATE, shift: int = 0) -> dict:
        if isinstance(a, dict) or isinstance(b, dict):
            from duel import arena  # arena가 학습 코드를 읽고, 학습 코드가 이 파일을 읽는다

            if shift:
                raise ValueError("GRU 모델은 판단을 어긋낼 수 없다")
            return arena.play(a, b, rounds, late_b, seed, threads=THREADS)
        return duel_eval(a, b, rounds, LATE, late_b, seed, shift_b=shift, threads=THREADS)

    return play


def model(path: str | Path) -> bytes | dict:
    """평가할 모델. GRU는 뽑지 못하므로 torch로 잰다."""
    if Path(path).suffix == ".pt" and MARK in (m := load(path))["net"]:
        return m
    return read(path)


def bots(play: Play, me: Player) -> tuple[list[Row], list[dict]]:
    """봇마다 한 줄. 결과 원본은 자리별 승률을 모을 때 쓴다."""
    rows, raw = [], []

    def add(label: str, name: Player, late: int, low: float) -> None:
        raw.append(play(me, name, late))
        rows.append(against(label, raw[-1], low))

    add("Mix 늦음 20", "Mix", 20, 0.75)
    for name in STYLES:
        add(f"{name} 늦음 18", name, 18, 0.65 if name == "Heavy" else 0.60)
    rows.append(Row("한 가지 봇 평균", sum(r.value for r in rows[1:]) / len(STYLES), 0.75))
    # torch로 잴 때는 연타하는 주기를 정할 수 없다
    for name in ["Tap"] if isinstance(me, dict) else TAPS:
        add(f"{name} 늦음 18", name, 18, 0.65)
    add("Random 늦음 18", "Random", 18, 0.95)
    add("가만히 있는 상대", constant(0), LATE, 0.95)
    return rows, raw


def mirror(play: Play, me: Player) -> tuple[list[Row], dict]:
    """자기 복사본과 싸운다. 판단을 어긋내도 반반이어야 학습이 박자에 매이지 않은 것이다."""
    same = play(me, me)
    rows = [Row("셀프 플레이 시간 초과", same["timeouts"] / rounds_of(same), None, 0.10)]
    for shift in () if isinstance(me, dict) else (1, 2, 3):
        rows.append(
            against(f"판단을 {shift}틱 어긋낸 복사본", play(me, me, LATE, shift), 0.46, 0.54)
        )
    return rows, same


def seat_gap(results: list[dict]) -> Row:
    """한 상대로는 오차가 커서 모든 상대의 평균으로 견준다."""
    both = [r["seat_rates"] for r in results if None not in r["seat_rates"]]
    gaps = [a - b for a, b in both]
    return Row("자리별 승률 차이", abs(sum(gaps) / len(gaps)), None, 0.04)


def table(
    play: Play,
    me: Player,
    past: dict[str, Player] | None = None,
    hunters: dict[str, Player] | None = None,
) -> list[Row]:
    rows, raw = bots(play, me)
    for name, old in (past or {}).items():
        raw.append(play(me, old))
        rows.append(against(f"예전 모델 {name}", raw[-1], 0.47))
    for name, foe in (hunters or {}).items():
        rows.append(against(f"사냥꾼 {name}의 승률", play(foe, me), None, 0.65))
        # 덜 배운 사냥꾼은 허점이 없다는 증거가 되지 못한다
        rows.append(against(f"사냥꾼 {name} 대 Mix", play(foe, "Mix", 20), 0.75))
    own, same = mirror(play, me)
    return [*rows, *own, seat_gap([*raw, same])]


def hunt_table(play: Play, me: Player, target: Player) -> list[Row]:
    """사냥꾼을 학습하는 동안 보는 표"""
    return [against("노린 AI", play(me, target)), against("Mix 늦음 20", play(me, "Mix", 20), 0.75)]


def show(rows: list[Row]) -> str:
    lines = ["| 항목 | 값 | 기준 | 결과 |", "|---|---|---|---|", *(r.show() for r in rows)]
    failed = [r.name for r in rows if not r.ok]
    return "\n".join([*lines, "", "불합격: " + ", ".join(failed) if failed else "모두 합격"])


def records(rows: list[Row]) -> list[dict]:
    return [{**asdict(r), "ok": r.ok} for r in rows]


def label(path: Path) -> str:
    """학습 이름과 파일 이름"""
    home = path.absolute().parent
    return f"{(home.parent if home.name == 'snaps' else home).name}/{path.stem}"


def named(paths: list[Path]) -> dict[str, Player]:
    out = {label(m): model(m) for m in paths}
    if len(out) != len(paths):
        raise SystemExit("이름이 같은 모델이 있어 일부가 평가에서 빠진다")
    return out


def other_rules(models: dict[str, Player], rules: int) -> list[str]:
    """지금과 다른 규칙으로 배운 모델. 결과를 지금 규칙의 실력으로 읽으면 안 된다."""
    learned = {n: m["rules"] if isinstance(m, dict) else rules_of(m) for n, m in models.items()}
    return [name for name, r in learned.items() if r not in (0, rules)]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help=".pt(학습 중에 저장한 것)나 .bin(뽑은 것)")
    p.add_argument("--past", type=Path, nargs="*", default=[], help="예전 모델")
    p.add_argument("--hunters", type=Path, nargs="*", default=[], help="이 모델을 노린 사냥꾼")
    p.add_argument("--rounds", type=int, default=512, help="중간 평가 512, 최종 평가 2048")
    p.add_argument("--seed", type=int, default=EVAL_SEED)
    p.add_argument("--out", type=Path, help="결과를 JSON으로도 적는다")
    args = p.parse_args()
    from maple_sim import duel_rules

    me, past, hunters = (named(ms) for ms in ([args.model], args.past, args.hunters))
    strange = other_rules(me | past | hunters, duel_rules())
    rows = table(player(args.rounds, args.seed), *me.values(), past, hunters)
    print(show(rows))
    if strange:
        print("주의: 다른 규칙으로 배운 모델: " + ", ".join(strange))
    missing = [n for n, v in (("예전 모델", past), ("사냥꾼", hunters)) if not v]
    if missing:
        print("재지 않음: " + ", ".join(missing))
    if args.out:
        result = {"other_rules": strange, "rows": records(rows)}
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
