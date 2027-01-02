# maple-rl

[한국어](README.md) · English · [日本語](README.ja.md)

This repo trains an AI to beat Verus Hilla with reinforcement learning. The game is [maple-sim](https://github.com/fff-2/maple-sim/blob/main/README.en.md), a 2D simulator of MapleStory boss fights. The algorithm is MaskablePPO.

The AI for 1v1 duels is trained here too. It has its own [usage guide](duel/README.md) and [results](experiments/report/08-duel.md), both in Korean. Everything below is about the boss fight.

[![The AI fighting Verus Hilla](https://raw.githubusercontent.com/fff-2/maple-sim/main/docs/images/battle.webp)](https://fff-2.github.io/maple-sim/?lang=en)

To see the trained AI, press `Watch the AI` on the [web version](https://fff-2.github.io/maple-sim/?lang=en).

## Current results

These are the win rates of the AI on the web. It plays the Basic Character and was trained at 1.2x damage.

| Damage multiplier | Hard | Extreme |
| --- | --- | --- |
| 1.5x | 100% | 99.8% |
| 1.2x | 99.9% | 98.9% |
| 1.1x | 18.6% | 4.1% |

A lower multiplier is harder. The time limit is 600 seconds, and even if you never stop attacking, the kill takes about 490 seconds at 1.2x and 530 at 1.1x. That's why the AI often runs out of time at 1.1x.

Skulls are lives, and a normal fight starts with 5. Starting with fewer, the win rate on Extreme at 1.2x looks like this.

| Starting skulls | 5 | 4 | 3 | 2 |
| --- | --- | --- | --- | --- |
| Win rate | 98.9% | 96.3% | 90.6% | 75.6% |

All of these are on seeds not used in training. I ran 1,024 fights each at 1.5x and 1.2x, and 512 each at 1.1x and for 4 skulls or fewer.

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
duel/             training for 1v1 duels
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
