from pathlib import Path

import pytest
import torch

from duel.evaluate import against, label, named, other_rules, seat_gap, show, table
from duel.export import constant, pack
from duel.train import Net

ME, OLD, HUNTER = b"me", b"old", b"hunter"


def result(p: float, n: int = 1000, timeouts: int = 0, gap: float = 0.0) -> dict:
    wins = round(p * n)
    seats = [p + gap / 2, p - gap / 2]
    return {"wins": wins, "draws": 0, "losses": n - wins, "timeouts": timeouts, "seat_rates": seats}


def play_with(**odds):
    def play(a, b, late_b=16, shift=0):
        calls.append((a, b, late_b, shift))
        if a == HUNTER:
            return result(0.8 if b == "Mix" else odds.get("hunter", 0.5))
        if b == ME:
            return result(0.5, timeouts=odds.get("timeouts", 0))
        name = b if isinstance(b, str) else "old" if b == OLD else "still"
        return result(odds.get(name, 0.97))

    calls = []
    play.calls = calls
    return play


def rows_of(play):
    return {r.name: r for r in table(play, ME, {"a": OLD}, {"h": HUNTER})}


def test_a_strong_model_passes_everything():
    play = play_with()
    rows = rows_of(play)
    assert all(r.ok for r in rows.values())
    assert "모두 합격" in show(list(rows.values()))
    assert (ME, "Mix", 20, 0) in play.calls and (ME, "Turtle", 18, 0) in play.calls
    assert [c[3] for c in play.calls if c[:2] == (ME, ME)] == [0, 1, 2, 3]
    # 명세 10장의 줄이 모두 있다
    assert len(rows) == 1 + 12 + 1 + 2 + 2 + 1 + 2 + 1 + 3 + 1


def test_each_line_can_fail():
    for odds, name in [
        ({"Mix": 0.74}, "Mix 늦음 20"),
        ({"Turtle": 0.59}, "Turtle 늦음 18"),
        ({"Heavy": 0.62}, "Heavy 늦음 18"),
        ({"Tap12": 0.64}, "Tap12 늦음 18"),
        ({"Random": 0.94}, "Random 늦음 18"),
        ({"still": 0.94}, "가만히 있는 상대"),
        ({"old": 0.46}, "예전 모델 a"),
        ({"hunter": 0.66}, "사냥꾼 h의 승률"),
        ({"timeouts": 101}, "셀프 플레이 시간 초과"),
    ]:
        rows = rows_of(play_with(**odds))
        assert [n for n, r in rows.items() if not r.ok] == [name]
        assert f"불합격: {name}" in show(list(rows.values()))


def test_draws_count_half_and_seats_are_averaged():
    r = {"wins": 2, "draws": 4, "losses": 4, "timeouts": 4, "seat_rates": [0.5, 0.3]}
    assert against("x", r).value == 0.4
    assert not seat_gap([result(0.5, gap=0.1)]).ok
    assert seat_gap([result(0.5, gap=0.1), result(0.5, gap=-0.1)]).ok


def model(rules: int = 7) -> dict:
    return {"net": Net([8]).state_dict(), "rules": rules, "late": 16}


def test_models_keep_the_name_of_their_training(tmp_path):
    assert label(Path("runs/duel/main/last.pt")) == "main/last"
    paths = [tmp_path / name / "snaps" / "0005.pt" for name in ("a", "b")]
    for p in paths:
        p.parent.mkdir(parents=True)
        torch.save(model(), p)
    assert list(named(paths)) == ["a/0005", "b/0005"]
    with pytest.raises(SystemExit):
        named([paths[0], paths[0]])


def test_models_from_other_rules_are_found():
    models = {"old": pack([model(6)]), "now": pack([model()]), "still": constant(0)}
    assert other_rules(models, 7) == ["old"]
