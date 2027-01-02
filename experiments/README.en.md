# Experiment report

[한국어](README.md) · English · [日本語](README.ja.md)

These are the experiments I ran while training an AI to beat Verus Hilla. This page only has the current results and the main points. The details of each experiment are in the [list below](#3-experiments). For the order they happened in, see the [experiment log](LOG.md). The papers I used are in the [references](REFERENCES.md).

All the results and methods on this page are for the boss fight. 1v1 duels are in a separate [duel report](report/08-duel.md).

Only this page is in English. The chapters in `report/`, the log and the references are in Korean.

<details>
<summary>Terms, if you're new here</summary>

- Skulls: your lives. When a red thread from the ceiling hits you, a green one turns red. Run out of green and you lose.
- Altar: turns all your red skulls green again and refills your HP. It only appears after threads have hit you a few times.
- Soul Split: takes your red skulls away every 60 seconds.
- Multiplier: your damage multiplier. Higher is easier. If you never stop attacking, the kill takes 585 seconds at 1x and 390 seconds at 1.5x. The time limit is 600 seconds.
- Observation: the numbers that go into the AI.

</details>

## Current results (2026-12-31)

![Extreme win rate by number of starting skulls](figures/by_skulls.en.svg)

| Starting skulls | 5 | 4 | 3 | 2 |
|---|---|---|---|---|
| Extreme win rate | **99.9%** | 98.9% | 95.3% | 88.0% |
| 95% interval | 99.6-100.0 | 98.1-99.4 | 93.8-96.4 | 85.9-89.8 |
| With the altar blocked (512 fights) | 99.6% | 97.3% | 94.5% | 77.1% |

The model is `long_mix`, playing the Basic Character at 1.5x damage. I ran 2,048 fights for 5 skulls and 1,024 for each of the others, on seeds not used in training. The first goal was to pass 90% on Extreme with 5 skulls, and that's done (section 3.52).

The model on the web is `basic_12`, which is `long_mix` trained further, down to 1.2x. These are 1,024 fights each on another set of seeds (number 134 in the [experiment log](LOG.md)).

| Multiplier | Hard | Extreme |
|---|---|---|
| 1.5x | 100% | 99.8% |
| 1.2x | 99.9% | 98.9% |

It still has weak spots. If the fight starts with red skulls already stacked up, the win rate on Extreme at 1.5x drops to 83.2%. The worst case is 1 green and 1 red, at 52%. Most of those losses come from getting hit by one more thread before an altar appears. Win rates for each combination are in section 3.53.

1.1x and below is still hard. `basic_12` wins 18.6% on Hard and 4.1% on Extreme at 1.1x (512 fights, number 137 in the [experiment log](LOG.md)). Even nonstop attacking takes about 530 seconds, which leaves only 70 seconds to stop attacking and dodge (section 3.53). On the new Easy, the same model wins 99.8% at 1.1x (512 fights, number 138).

## What helped

Rules and difficulty differ between experiments, so you can't compare one row with another. Only compare within a row.

| Change | Win rate | Conditions | Section |
|---|---|---|---|
| Telling it which spots the poison mist reaches | 27.1 → 68.9% | 1.5x Hard, 5 skulls. Before the skull rules were fixed (section 3.47) | 3.36 |
| Telling it when each action would get it hit | 50.6 → 67.6% | 1.5x, 20% poison, 2 skulls, 512 fights | 3.52 |
| Further training with 3 and 4 skulls mixed in with 2 and 5 | 68.2 → 95.3% | Extreme (before attack damage was raised), 5 skulls | 3.52 |
| More practice with few skulls or low HP | 69.8 → 88.0% | Extreme, 2 skulls. Four training runs combined | 3.52 |
| Simulating a few seconds ahead during the fight to pick an action | 44.8 → 71.9% | 1.5x, 20% poison, 2 skulls, 160 fights. Not in use because it takes too much compute | 3.52 |
| Training 100 million more steps with 2,048 fights at once | about 5 → 76.2% | 3x Hard. Other settings changed too, so I can't say how much of the gain came from this | 3.33 |

## What didn't help

| Tried | Result | Section |
|---|---|---|
| Teaching the model actions found by simulating ahead | 39.4%. No real difference: 41.9% without it | 3.52 |
| Having a model that can't see the computed danger values copy one that can | 15.8%, against 27.3% without copying (25 million steps) | 3.52 |
| Averaging four models trained further from the same one | 75.3%. The best single model got 76.2% | 3.33 |
| Further training of a large network at a high learning rate | Fell from 66% to 14-42% within 5 million steps | 3.19 |
| Altar practice and a healing bonus | 0-0.2% (3x). It didn't learn to heal either | 3.6 |

## Limits

- It leans heavily on values the simulator computes for it. 32 of the observation values say when each action would get hit. When I hid them from an earlier model, `long_ext30`, it lost all 512 fights (section 3.52).
- `long_mix` is a single model that was trained further many times. I haven't checked whether starting over from scratch gives the same results. Most of the other comparisons also used one seed only.
- Some training runs used code that wasn't committed (`commit` ends in `-dirty`). You can't reproduce those exactly from the commit alone.
- I wanted a setup where the AI has to use the altar to win, but I didn't get one. With 5 skulls, it still wins 99.6% with the altar blocked.
- I changed the game rules several times along the way (sections 3.7, 3.8, 3.14, 3.16, 3.23, 3.47, 3.50, 3.52 and 3.53). That makes it hard to compare win rates directly between sections. Partway through section 3.52, the Soul Split interval changed to 60 seconds.
- Some of the boss numbers, and the Basic Character's attack range and invincibility skill, are estimates or placeholder values.

## Next

1. Train `basic_12` further at 1.1x (on hold)
2. Fix the predicted win chance reading too low around 1.1x (on hold)
3. Train Adele on the new rules, where she picks attack skills one by one (on hold)
4. Take out the computed values and have the AI predict them itself (on hold)
5. Train again from scratch on a different seed to see if the results hold up

## 1. Problem

[maple-sim](https://github.com/fff-2/maple-sim/blob/main/README.en.md) is a 2D simulator running at 60Hz, and the AI picks an action 15 times a second. The game rules are in the [boss doc](https://github.com/fff-2/maple-sim/blob/main/docs/en/bosses/verus_hilla.md) and the [class doc](https://github.com/fff-2/maple-sim/blob/main/docs/en/jobs/basic.md).

- Class: the Basic Character (move, jump, basic attack, dash, invincibility skill). Adele only comes up in section 3.53.
- Difficulty: I started at 3x, and 1.5x is the standard now. On Extreme the threads drop at random, poison does 30% per second (10% on Hard), touching a downed add (Greed Echo) costs 20% (10% on Hard), and all other attacks hit 1.5x as hard.
- Observation: 534 numbers. It started at 139 and grew over time, and `long_mix` was trained when it was 522. The model has no memory. Instead, it's told how long ago each pattern came out.
- Actions: 27. `long_mix` was trained when there were 15. Actions that can't be used right now are masked out.
- A fight ends when the boss dies, when there are 0 green skulls left, or when time runs out.

### Rewards

| Item | Default | `long_mix` |
|---|---|---|
| Damage (per 100% of boss HP) | +100 | +200 |
| Time (per action) | -0.003 | same |
| Each skull lost for good | -8 | -16 |
| Clear | +50, plus 50 × fraction of time left | same |
| Loss or timeout | -40 | same |
| Change in state score | γΦ(next) - Φ(now) | same |

```text
Φ = (8 × (HP fraction - 1) - 3 × red skulls) × (1 - p)
p = 0.6 × (lit candles / candles needed) + 0.4 × (altar clearing progress)
```

To heal, you have to get hit by threads on purpose to light candles, so getting hit has no penalty of its own. Φ is 0 at the start and the end, so it doesn't change the optimal policy (potential-based shaping).

## 2. Method

I used MaskablePPO (sb3-contrib). The policy and value networks are separate, 256×2 each, with about 400,000 parameters for `long_mix`. Only the rewards are normalized.

| Setting | At first | `long_mix` |
|---|---|---|
| Fights at once | 512 | 2,048 |
| Steps collected per fight | 128 | 128 |
| Batch size, epochs | 8192, 4 | 8192, 4 |
| Learning rate | 3e-4 | 1.5e-4 → 3e-5 |
| Entropy coefficient | 0.008 | 0.003 → 0.001 |
| γ, GAE λ | 0.999, 0.95 | 0.9995, 0.95 |

`long_mix` was trained with random threads, random starting positions and a mix of 2 to 5 skulls. 35% of the fights start with red skulls stacked up (`--brink`), and 40% of the rest start at low HP (`--hurt`). Some fights start with the boss already partway down (`--late-start`), and 20% goes to replaying scenes it lost (`--retry-share`). Everything it plays is also flipped left to right and used for training a second time (`--mirror`). The full settings are in [`data/long_mix_config.json`](data/long_mix_config.json).

This is the chain of training runs that led to `long_mix`. Steps are cumulative from the very start.

| Model | Steps | Change | Section |
|---|---|---|---|
| `z_two_b` | 200M | From scratch. 3x, 2 skulls, random threads and positions | 3.49 |
| `k_aug` | 300M | Left-right mirroring | 3.50 |
| `t_down` | 400M | Poison and Greed Echo at 20%. Lowered bit by bit from 3x to 1.75x | 3.52 |
| `long_down` | 600M | Lowered to 1.5x, long run | 3.52 |
| `long_hit` | 750M | Double damage reward, decaying learning rate, no altar practice | 3.52 |
| `long_see` | 900M | Added when each action would run into danger to the observation | 3.52 |
| `long_five`, `long_five2` | 1.01B | Mixed in 5 skulls, then 3 and 4 as well | 3.52 |
| `long_ext`, `long_ext30` | 1.18B | Attacks 1.5x, poison 30% | 3.52 |
| `long_few` | 1.35B | More fights with 2 to 4 skulls | 3.52 |
| `long_brink`, `long_brink60` | 1.4B | Starts with red skulls stacked up, Soul Split every 60 seconds | 3.52 |
| `long_mix` | 1.6B | Mixed all skull combinations and HP levels | 3.52 |

`basic_12`, the model on the web, is `long_mix` trained for 75 million more steps at 1.1x (`basic_11`) and then 200 million at 1.2x. That's about 1.9 billion steps in total. Its settings are in [`data/basic_12_config.json`](data/basic_12_config.json).

### Evaluation

| Type | Seeds | Fights | Used for |
|---|---|---|---|
| Evaluation during training | from 1 billion | 64-512 | Learning curves, picking the best model |
| Test (sections 3.1-3.12) | from 2 billion | 512 | Results table in each section |
| Test (from section 3.12) | new seeds from 3 billion up | mostly 512-2,048 | Comparisons and final results |

Training uses seeds starting from `--seed` × 100 million. In evaluation, the model always takes its most likely action. The 95% intervals (written as ± in the chapters) are based on how much fights vary, so they don't cover the differences you'd get from training again.

The machine is a Ryzen 5 9600 with an RTX 5060 Ti 16GB, on WSL 2. With one training run at a time, I get about 40,000 to 60,000 steps per second, evaluation included.

## 3. Experiments

| Section | File | What I found |
|---|---|---|
| 3.1-3.8 | [First runs and rewards](report/01-first-runs.md) | It learned faster once some fights started with the boss already damaged. It didn't learn to heal |
| 3.9-3.19 | [Model size, combining models, encouraging altar use](report/02-size-and-altar.md) | Combining several models raises the win rate. Large networks fell apart during further training |
| 3.20-3.32 | [Memory, simulating ahead, rewinding](report/03-memory-and-lookahead.md) | Simulating ahead helped a lot during fights, but I couldn't teach those actions to the model |
| 3.33-3.41 | [1.5x and the shape of the observation](report/04-observation.md) | The win rate went up with many fights at once, long training, and showing it the danger at each spot |
| 3.42-3.51 | [2 skulls and the altar](report/05-two-skulls.md) | It started using the altar once I randomized starting positions and threads and trained from scratch |
| 3.52 | [Winning on Extreme](report/06-extreme.md) | Passed a 90% win rate. Showing the danger of each action and mixing the starting states helped the most |
| 3.53 onward | [Low multipliers, Adele, predicted win chance](report/07-low-damage-and-adele.md) | Further training on Adele worked. The Basic Character got down to 1.2x, and 1.1x is still hard |
| D.1 onward | [1v1 duels](report/08-duel.md) | Beats the bots almost every time. The win rate of simple tactics against it fell from 59-70% to around 2% |

The experiment log and the references use the same section numbers. Numbers starting with D are for 1v1 duels. The old chapter 4, on why the first model couldn't win, is at the very end of [First runs and rewards](report/01-first-runs.md).

## Run it yourself

This is an example of training a new model from scratch. It won't get you the results above. `long_mix` had 1.6 billion steps in total, each model continuing from the last, and the model file isn't public.

```bash
# Train
uv run python train_ppo.py --name my_run --damage-mult 1.5 --steps 30000000 --late-start 0.5 0.1

# Measure the win rate for each number of starting skulls (Extreme at 1.5x, needs CUDA)
PYTHONPATH=. uv run python experiments/probes/win_rate/by_skulls.py runs/my_run/best.zip --seed 3790000000

# Test and save the numbers to data/
uv run python experiments/scripts/report.py my_run

# Rebuild the tables in sections 3.1-3.8 and the figure on this page
uv run python experiments/scripts/report.py
uv run python experiments/scripts/figures.py

# The analysis from the old chapter 4
uv run python experiments/scripts/analyze.py late
```

Use a new name. If you reuse the name of an existing experiment, old test values get mixed in. To reproduce old numbers exactly, you have to roll `sim/` back to the `sim_commit` in `config.json`. The commit `c6d2d2e` in sections 3.1 and 3.2 no longer exists. Use `d5069f2`, which has the same contents.

### Folders

- `data/<experiment>.json`: settings, test results, evaluations during training, learning curves (averaged into 60 intervals)
- `data/decisions.json`: test results used to pick models. `data/collapse.json` is the data for section 3.19
- `data/duel/`: settings and evaluations for 1v1 duels
- `scripts/`: scripts that make the report's tables and figures
- `probes/`: measurement scripts I wrote to track down causes. Run them from the top of the repo with `PYTHONPATH=.`

| Folder | What it measures |
|---|---|
| `probes/win_rate/` | Win rate under different conditions |
| `probes/losses/` | Why it gets hit, why it loses |
| `probes/altar/` | Altar use |
| `probes/search/` | Simulating a few seconds ahead |
| `probes/network/` | Checks on the policy and value networks |
| `probes/rust/` | Measurement tools written in Rust |
| `probes/duel/` | Weaknesses and reaction speed of the duel AI |
