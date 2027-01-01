# maple-rl

[한국어](README.md) · English · [日本語](README.ja.md)

This repo trains an AI to beat Verus Hilla with reinforcement learning. The game is [maple-sim](https://github.com/fff-2/maple-sim/blob/main/README.en.md), a 2D simulator of MapleStory boss fights. The algorithm is MaskablePPO.

[![The AI fighting Verus Hilla](https://raw.githubusercontent.com/fff-2/maple-sim/main/docs/images/battle.webp)](https://fff-2.github.io/maple-sim/?lang=en)

To see the trained AI, press `Watch the AI` on the [web version](https://fff-2.github.io/maple-sim/?lang=en).

## Current results

| Starting skulls | 5 | 4 | 3 | 2 |
| --- | --- | --- | --- | --- |
| Extreme win rate | 99.9% | 98.9% | 95.3% | 88.0% |

This is the Basic Character at 1.5x damage. Skulls are lives, and a normal fight starts with 5. I ran 2,048 fights for 5 skulls and 1,024 for each of the others, on seeds not used in training.

At 1.5x, the kill takes about 390 seconds if you never stop attacking (the time limit is 600 seconds). The AI on the web is this model trained further, down to 1.2x. At 1.2x it wins 99.9% on Hard and 98.9% on Extreme. At 1.1x it often runs out of time and wins only 18.6% on Hard and 4.1% on Extreme.

The AI gets more information than what's on the screen. For each action, the simulator tells it when that action would get it hit.

The experiments so far are written up in the [experiment report](experiments/README.en.md). For the order they happened in, see the [experiment log](experiments/LOG.md). The papers I used are in the [references](experiments/REFERENCES.md). The log and the references are only in Korean.

## Install

You need [uv](https://docs.astral.sh/uv/) and Rust.

```bash
git clone --recurse-submodules https://github.com/fff-2/maple-rl.git
cd maple-rl && uv sync
```

## Usage

```bash
# Train (results go to runs/smoke/)
uv run python train_ppo.py --steps 500000 --name smoke

# See the learning curves
uv run tensorboard --logdir runs

# Compare with the rule-based bot and random actions
uv run python evaluate.py runs/smoke/best.zip --damage-mult 3

# Run the tests
uv run pytest tests
```

500,000 steps only tells you the install works. It won't win anything.

`--damage-mult` is your damage multiplier, and higher is easier. The default is 3x for training and 1x for evaluation, so always pass the multiplier you trained with when you evaluate. To change class, use something like `--job adele`.

Trained models aren't in the repo. Only the weights the web version uses are public, in [`web/ai`](https://github.com/fff-2/maple-sim/tree/main/web/ai) in maple-sim.

## Folders

```text
train_ppo.py      training
evaluate.py       evaluation
core/             environment wrapper, networks, left-right mirroring
tools/            model conversion tools
methods/          training methods tried in the experiments
experiments/      report and experiment data
tests/
sim/              maple-sim (submodule)
```

Run the files in `tools` and `methods` like this: `uv run python -m tools.widen`.

| File | What it does |
| --- | --- |
| `tools/widen.py` | Lets you keep using an old model after observations or actions are added |
| `tools/export_actor.py` | Converts a model to the weight file for the web |
| `tools/win_chance.py` | The model behind the win chance shown on the web |
| `tools/grow.py` | Moves a model to a different size (distillation) |
| `methods/expert.py`, `coach.py`, `taught.py`, `correct.py` | Simulate a few seconds ahead and teach the model the actions found that way |
| `methods/focus.py` | Practices the situations with a large TD error |
| `methods/altar_rule.py` | A rule for using the altar |

## Updating the simulator

All the game rules are in maple-sim. To use a newer version, update the submodule and build again.

```bash
git submodule update --remote --merge sim   # move sim to the latest main
uv sync
git add sim && git commit -m "Update simulator"
```

The version each model was trained on is saved as `sim_commit` in `runs/<name>/config.json`. If observations or actions were only added at the end, you can keep training an old model with `tools/widen.py`. If their order or meaning changed, you have to train a new one.
