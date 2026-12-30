"""보고서의 그림을 만든다. 값은 보고서 3.52절의 `long_mix` 결과 표에서 옮긴 것이다.

uv run python experiments/scripts/figures.py
"""

from pathlib import Path

SKULLS = [5, 4, 3, 2]
# (이름, 승률, 95% 구간, 선 색)
MODELS = [
    ("이전 모델 (long_ext30)", [98.9, 95.6, 87.0, 69.8], None, "#eb6834"),
    (
        "지금 모델 (long_mix)",
        [99.9, 98.9, 95.3, 88.0],
        [(99.6, 100.0), (98.1, 99.4), (93.8, 96.4), (85.9, 89.8)],
        "#2a78d6",
    ),
]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
W, H, LEFT, RIGHT, TOP, BOTTOM = 720, 360, 64, 200, 56, 52


def x(i: int) -> float:
    return LEFT + 30 + i * (W - LEFT - RIGHT - 60) / (len(SKULLS) - 1)


def y(rate: float) -> float:
    return TOP + (100 - rate) / 50 * (H - TOP - BOTTOM)


def text(
    px: float, py: float, words: str, size=13, color=MUTED, anchor="middle", weight=400
) -> str:
    return (
        f'<text x="{px:.1f}" y="{py:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def by_skulls() -> str:
    end = W - RIGHT
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif" role="img">',
        "<title>시작 해골 수에 따른 익스트림 승률</title>",
        f'<rect width="{W}" height="{H}" rx="8" fill="#fcfcfb"/>',
        text(20, 28, "시작 해골 수에 따른 익스트림 승률", 16, INK, "start", 600),
    ]
    for rate in range(50, 101, 10):
        out.append(f'<path d="M{LEFT} {y(rate):.1f}H{end}" stroke="{GRID}"/>')
        out.append(text(LEFT - 10, y(rate) + 4, f"{rate}%", anchor="end"))
    out.append(f'<path d="M{LEFT} {y(90):.1f}H{end}" stroke="{MUTED}" stroke-dasharray="5 4"/>')
    out += [text(x(i), H - 28, f"{k}개", 14, INK) for i, k in enumerate(SKULLS)]
    out.append(text((LEFT + end) / 2, H - 9, "전투를 시작할 때의 해골 (세로축은 50%부터)", 12))
    for name, rates, spans, color in MODELS:
        points = " ".join(f"{x(i):.1f},{y(r):.1f}" for i, r in enumerate(rates))
        out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for i, r in enumerate(rates):
            if spans:
                low, high = spans[i]
                out.append(
                    f'<path d="M{x(i):.1f} {y(low):.1f}V{y(high):.1f}" stroke="{color}" stroke-width="2"/>'
                )
                out.append(text(x(i), y(r) + (26 if r < 90 else -12), f"{r}%", 13, INK, weight=600))
            out.append(
                f'<circle cx="{x(i):.1f}" cy="{y(r):.1f}" r="5" fill="{color}" stroke="#fcfcfb" stroke-width="2"/>'
            )
        if not spans:
            out.append(text(x(3), y(rates[3]) + 22, f"{rates[3]}%", 13, INK))
        out.append(text(x(3) + 16, y(rates[3]) + 5, name, 13, INK, "start"))
    out.append(text(end + 6, y(90) - 6, "목표 90% (5개)", 12, anchor="start"))
    return "\n".join(out) + "\n</svg>\n"


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "figures" / "by_skulls.svg"
    path.parent.mkdir(exist_ok=True)
    path.write_text(by_skulls(), encoding="utf-8")
    print(path.name)
