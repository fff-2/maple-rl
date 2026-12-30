"""`runs/`의 결과를 `experiments/data/`에 옮기고, `report/01-first-runs.md`의 표를 그 수치로 다시 만든다.

그 글에 `<!-- final: 실험 ... -->`, `<!-- curve damage: 실험 ... -->`를 쓰고
`<!-- end -->`로 닫으면 그 사이를 표로 채운다.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
DATA = HERE / "data"
REPORT = HERE / "report" / "01-first-runs.md"
sys.path.insert(0, str(ROOT))

# 학습(0부터)과 모델 선택(10억부터)에 쓰지 않은 시드
TEST_SEED = 2_000_000_000
TEST_EPISODES = 512
CURVES = (
    "battle/clear_rate",
    "battle/damage",
    "battle/seconds",
    "battle/purifies",
    "battle/skulls_lost",
    "altar/level",
    "altar/solved",
    "altar/practice",
    "altar/normal",
    "curriculum/max_hp",
    "train/approx_kl",
    "train/entropy_loss",
    "train/explained_variance",
    "train/value_loss",
)


def load(name: str) -> dict:
    return json.loads((DATA / f"{name}.json").read_text())


def save(name: str, d: dict) -> None:
    text = json.dumps(d, ensure_ascii=False, indent=1)
    # 숫자 배열은 한 줄로 모은다
    text = re.sub(r"\[\s+([-\d.,\se]+?)\s+\]", lambda m: f"[{' '.join(m[1].split())}]", text)
    (DATA / f"{name}.json").write_text(text + "\n")


def curves(run: Path, points: int = 60) -> dict:
    """TensorBoard 기록을 구간 평균으로 줄인다."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(next((run / "tb").iterdir())), size_guidance={"scalars": 0})
    events.Reload()
    out = {}
    for tag in CURVES:
        if tag not in events.Tags()["scalars"]:
            continue
        rows = events.Scalars(tag)
        chunks = [c for c in np.array_split(rows, min(points, len(rows)))]
        out[tag] = {
            "steps": [int(c[-1].step) for c in chunks],
            "value": [round(float(np.mean([x.value for x in c])), 5) for c in chunks],
        }
    return out


def test(policy, config: dict) -> dict:
    from evaluate import evaluate

    kw = {"job": config["job"], "damage_mult": config["damage_mult"]}
    return evaluate(policy, episodes=TEST_EPISODES, seed=TEST_SEED, **kw)


def export(name: str) -> None:
    """끝난 학습 하나를 옮긴다. 시험 평가는 처음 한 번만 한다."""
    from sb3_contrib import MaskablePPO

    from evaluate import model_policy

    run = ROOT / "runs" / name
    config = json.loads((run / "config.json").read_text())
    rows = [json.loads(line) for line in (run / "eval.jsonl").read_text().splitlines()]
    if rows[-1]["steps"] < config["steps"]:
        print(f"{name}: 아직 학습 중이라 건너뜀")
        return
    old = load(name) if (DATA / f"{name}.json").exists() else {}
    if not (result := old.get("test")):
        model = MaskablePPO.load(run / "best.zip", device="cpu")
        result = {"model_steps": model.num_timesteps, **test(model_policy(model), config)}
    save(name, {"config": config, "test": result, "eval": rows, "curves": curves(run)})
    print(f"{name}: 저장")


def export_baselines() -> None:
    from evaluate import random_policy, scripted

    config = {"job": "basic", "damage_mult": 3.0}
    for name, policy in (("random", random_policy()), ("scripted", scripted)):
        if not (DATA / f"{name}.json").exists():
            save(name, {"config": config, "test": test(policy, config)})


def final_table(names: list[str]) -> str:
    out = [
        "| 실험 | 모델 시점 | 클리어 | 깎은 HP | 생존(초) | 실 피격 | 정화 | 사망 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n in names:
        r = load(n)["test"]
        steps = f"{r['model_steps'] / 1e6:.1f}M" if "model_steps" in r else "-"
        half = 1.96 / np.sqrt(TEST_EPISODES)
        out.append(
            f"| `{n}` | {steps} | {r['clear_rate']:.1%} | {r['damage']:.1%} ± {r['damage_std'] * half:.1%} "
            f"| {r['seconds']:.0f} ± {r['seconds_std'] * half:.0f} | {r['thread_hits']:.1f} "
            f"| {r['purifies']:.2f} | {r['deaths']:.1f} |"
        )
    return "\n".join(out)


def curve_table(key: str, names: list[str]) -> str:
    runs = {n: {round(e["steps"] / 1e6): e[key] for e in load(n)["eval"]} for n in names}
    steps = sorted({s for r in runs.values() for s in r})
    fmt = "{:.1%}" if key in ("damage", "clear_rate") else "{:.2f}"
    out = ["| 실험 | " + " | ".join(f"{s}M" for s in steps) + " |", "|---" * (len(steps) + 1) + "|"]
    for n, r in runs.items():
        cells = (fmt.format(r[s]) if s in r else "" for s in steps)
        out.append(f"| `{n}` | " + " | ".join(cells) + " |")
    return "\n".join(out)


def fill(text: str) -> str:
    def table(m: re.Match) -> str:
        kind, names = m[1].split(), m[2].split()
        body = final_table(names) if kind[0] == "final" else curve_table(kind[1], names)
        return f"<!-- {m[1]}: {m[2]} -->\n{body}\n<!-- end -->"

    return re.sub(
        r"<!-- (final|curve \w+): ([^>]+?) -->\n.*?<!-- end -->", table, text, flags=re.DOTALL
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", help="옮길 runs/ 아래 이름. 없으면 표만 다시 만든다")
    args = p.parse_args()
    if args.runs:
        import torch

        torch.set_num_threads(2)
        DATA.mkdir(exist_ok=True)
        export_baselines()
        for name in args.runs:
            export(name)
    if REPORT.exists():
        REPORT.write_text(fill(REPORT.read_text()))


if __name__ == "__main__":
    main()
