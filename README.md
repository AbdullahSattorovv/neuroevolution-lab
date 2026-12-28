# Neuroevolution Lab

How well does an evolved agent cope with conditions it never trained on? NEAT on Flappy Bird, with a controlled ablation study and an [interactive demo](https://abdullahsattorovv.github.io/neuroevolution-lab/).

[![Python CI](https://github.com/AbdullahSattorovv/neuroevolution-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdullahSattorovv/neuroevolution-lab/actions/workflows/ci.yml)

Modular neuroevolution (NEAT) training, deterministic evaluation, and replay harness for Flappy Bird built with `neat-python` and `pygame`.

> **Attribution:** Core Flappy Bird physics and NEAT baseline follow Tech With Tim's NEAT Flappy Bird implementation (`flappy_bird.py`), refactored into a testable Python package (`src/neat_flappy/`) with procedural sprite rendering fallback, headless CI execution, deterministic RNG seeding, and collision-loop fixes.

## Live demo

The [web demo](https://abdullahsattorovv.github.io/neuroevolution-lab/) has three modes: watch PPO learn, watch a population evolve, or fly yourself. The learning code is in `lab.js`, with no dependencies.

## Reinforcement learning vs evolution

Mean solve rate over seeds 1-10 (20 unseen pipe sequences, score 20). Both train on random gaps of 150-220 px from the same three inputs. Budgets are counted in environment steps (one bird, one frame); each value is measured after the first update that reaches the budget.

| Steps | Evolution, gap 180 | PPO, gap 180 | Evolution, gap 160 | PPO, gap 160 |
|---|---|---|---|---|
| 25k | 90% | 0% | 1% | 0% |
| 50k | 91% | 57% | 7% | 0% |
| 100k | 100% | 96% | 26% | 0% |
| 200k | 100% | 100% | 17% | 0% |
| 400k | 100% | 100% | 48% | 0% |

- Evolution needs fewer steps here and does better at the narrower gap. PPO matches it at 180 px.
- An earlier PPO version treated the score cap as a crash and fell to 0% at 400k steps. Bootstrapping the value at the cap, plus learning-rate decay, removed the collapse (both changed together).
- Limits: one small game, different network sizes (evolution 3-4-1, PPO 3-16-1 with a separate critic), and no hyperparameter search for either method.

Test with `node --test tests/lab.test.js`.

## Study: what makes an evolved agent generalize?

A 2x2 ablation with 10 training seeds per condition and 25 generations each. **Observations**: raw (height and unsigned edge distances) or extended (scaled signed offsets, velocity, horizontal distance). **Training gap**: fixed at 200 px or sampled per pipe from 150–220 px.

Solve rate (score 50) on 100 unseen pipe sequences, mean over seeds [95% bootstrap interval]:

| Condition | Gap 200 | Gap 180 | Gap 160 | Gap 200, noise ±20 px |
|---|---|---|---|---|
| Raw, fixed | 98% [94, 100] | 45% [18, 73] | 10% [0, 30] | 7% [0, 21] |
| Raw, randomized | 100% | 100% | 77% [59, 94] | 62% [55, 68] |
| Extended, fixed | 100% | 43% [13, 73] | 0% | 8% [0, 18] |
| Extended, randomized | 98% [95, 100] | 98% [95, 100] | 32% [15, 52] | 12% [1, 27] |

**Findings**

- Randomizing the gap during training is the change that matters, with both observation sets.
- Extended observations did **not** help. With randomized training they did worse at 160 px and under noise. The cause is untested; the comparison changes scaling, sign and features together.
- No condition solves a 140 px gap (outside every training range) or tolerates ±40 px noise.

**Limits:** one game, small networks, three training episodes per genome, and a box-collision simulator (`sim.py`) whose scores are not comparable with the pygame benchmark.

Reproduce:

```bash
rm docs/study_runs.json          # otherwise cached runs are reused
python -m neat_flappy.study
```

## Key Improvements

- **Zero-Crash Procedural Sprite Fallback (`src/neat_flappy/assets.py`)**: Automatically generates anti-aliased `pygame.Surface` sprites (background, animated bird frames, pipes, scrolling base) when `imgs/` PNG assets are not present.
- **Bug Fixes & Reproducibility (`src/neat_flappy/game.py`)**: Replaced in-loop list popping (`birds.pop(...)` during iteration) with safe index filtering, eliminated $O(N^2)$ `birds.index()` lookups, and seeded `random.Random` instances per episode/generation.
- **Headless Training & CLI (`src/neat_flappy/cli.py`)**: Supports `SDL_VIDEODRIVER=dummy` headless training, multi-episode seeded benchmarking (`eval`), and policy playback (`replay`).
- **Reproducible Experiments (`src/neat_flappy/plotting.py`)**: `train --plot` saves best/mean fitness curves; `sweep` trains across consecutive seeds and reports generations-to-solve.
- **Automated Quality Gates**: Configured `pyproject.toml`, `ruff` linting, `pytest` unit/smoke suite, and GitHub Actions CI.

## Architecture

- **Inputs (3)**: `[bird.y, |bird.y - top_pipe_y|, |bird.y - bottom_pipe_y|]`
- **Topology**: NEAT feedforward network (`tanh` activation, `pop_size = 50`, `fitness_threshold = 100`)
- **Output (1)**: Jump triggered when output `> 0.5`

## Quickstart

```bash
pip install -e ".[dev]"

# Benchmark the committed policy across 5 seeded episodes (headless)
python -m neat_flappy.cli eval --model best.pickle --episodes 5 --seed 42

# Train a new NEAT policy headlessly
python -m neat_flappy.cli train --config config-feedforward.txt --generations 20 --seed 42

# Multi-seed reproducibility sweep (writes JSON + bar chart)
python -m neat_flappy.cli sweep --seeds 10 --generations 30 --plot docs/seed_sweep.png --json-out docs/seed_sweep.json

# Replay interactively in a window
python -m neat_flappy.cli replay --model best.pickle --episodes 1
```

## Observed Benchmark (`best.pickle`)

Evaluated across 5 seeded headless episodes (`seed=42..46`, `max_score=50`, `max_steps=5000`):

- **Mean Score**: `26.20` (`std = 20.10`, `min = 1`, `max = 50`)
- **Mean Survival Steps**: `2004.0`
- **Score-Cap Episodes Reached (`50`)**: `2 / 5` (`seed=44`, `seed=45`)

## Seed Sweep (10 seeds, `config-feedforward.txt`)

![Generations to reach the fitness threshold per seed](docs/seed_sweep.png)

All 10 seeds (`0..9`) reach `fitness_threshold = 100` within **2 generations** (mean **1.7**, 0 unsolved runs; raw numbers in `docs/seed_sweep.json`). This indicates the task with the 3-feature observation is easy for NEAT at `pop_size = 50`; the interesting open question is robustness, which is why `eval` reports the spread across seeded episodes (`std = 20.1` above) rather than a single score.

## Testing

```bash
SDL_VIDEODRIVER=dummy pytest -v
ruff check src tests scripts flappy_bird.py
```
