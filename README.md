# Neuroevolution Lab

**Does an AI that learned a task still work when the task changes?** This project compares neuroevolution and reinforcement learning (PPO) on a Flappy Bird style game, with a controlled generalization study and a live demo.

[![Python CI](https://github.com/AbdullahSattorovv/neuroevolution-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdullahSattorovv/neuroevolution-lab/actions/workflows/ci.yml)

### [Open the live demo](https://abdullahsattorovv.github.io/neuroevolution-lab/)

![The live demo: the flight scene beside the network diagram, learning curves and stress test](docs/demo.png)

## What you can do in the demo

| | |
|---|---|
| **Watch two methods learn** | A genetic algorithm flies 60 birds per generation; PPO trains one policy from batches of attempts. |
| **See each decision** | The network diagram and sensor lines update live with the three inputs and the resulting flap or glide. |
| **Compare learning speed** | Both methods are plotted as share of unseen courses solved against frames of practice. |
| **Stress test the result** | Narrow the gap or add sensor noise, score both models on 20 unseen courses, then watch a test flight. |
| **Fly it yourself** | Same physics as the agents. |

Everything runs in the browser in plain JavaScript, with no libraries. PPO and the genetic algorithm are implemented directly in [`lab.js`](lab.js).

## Key results

- **Varying the gap during training matters most.** Evolved agents trained on a fixed 200 px gap solve 43-45% of courses at 180 px; with randomized gaps they solve 98-100%.
- **More input features did not help.** With randomized training, the extended observations did worse at 160 px and under sensor noise.
- **Evolution needed fewer frames than PPO here** and coped better with a narrower gap. The comparison has limits, listed below.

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

## How it works

| Part | Inputs | Network | Training |
|---|---|---|---|
| Browser, evolution | gap top and bottom offsets, vertical speed | 3-4-1, `tanh` | genetic algorithm: elitism, crossover, Gaussian mutation |
| Browser, PPO | same | 3-16-1 actor, separate critic | clipped PPO with GAE and Adam |
| Python (`neat_flappy`) | bird height, distances to both gap edges | evolved topology | NEAT (`neat-python`), population 50 |

| File | Contents |
|---|---|
| `lab.js` | Physics, genetic algorithm, PPO, held-out scoring |
| `render.js`, `panels.js`, `app.js` | Scene and bird drawing, charts, UI |
| `src/neat_flappy/` | NEAT training, simulator, ablation study, CLI |
| `tests/` | Node and pytest suites, run in CI |

## Quickstart

The demo needs no build step: open `index.html`, or serve the folder.

```bash
python -m http.server          # then visit http://localhost:8000
node --test tests/lab.test.js
```

Python experiments:

```bash
pip install -e ".[dev]"
python -m neat_flappy.cli eval --model best.pickle --episodes 5 --seed 42
python -m neat_flappy.cli train --config config-feedforward.txt --generations 20 --seed 42
python -m neat_flappy.cli sweep --seeds 10 --generations 30 --plot docs/seed_sweep.png --json-out docs/seed_sweep.json
SDL_VIDEODRIVER=dummy pytest -v
ruff check src tests flappy_bird.py
```

## NEAT baseline

### Observed Benchmark (`best.pickle`)

Evaluated across 5 seeded headless episodes (`seed=42..46`, `max_score=50`, `max_steps=5000`):

- **Mean Score**: `26.20` (`std = 20.10`, `min = 1`, `max = 50`)
- **Mean Survival Steps**: `2004.0`
- **Score-Cap Episodes Reached (`50`)**: `2 / 5` (`seed=44`, `seed=45`)

### Seed Sweep (10 seeds, `config-feedforward.txt`)

![Generations to reach the fitness threshold per seed](docs/seed_sweep.png)

All 10 seeds (`0..9`) reach `fitness_threshold = 100` within **2 generations** (mean **1.7**, 0 unsolved runs; raw numbers in `docs/seed_sweep.json`). This indicates the task with the 3-feature observation is easy for NEAT at `pop_size = 50`; the interesting open question is robustness, which is why `eval` reports the spread across seeded episodes (`std = 20.1` above) rather than a single score.

## Attribution

Core Flappy Bird physics and the NEAT baseline follow Tech With Tim's NEAT Flappy Bird implementation (`flappy_bird.py`), refactored into a tested Python package with procedural sprites, headless CI, deterministic seeding and collision-loop fixes.
