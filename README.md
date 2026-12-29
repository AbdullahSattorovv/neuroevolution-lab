# Neuroevolution Lab

**Does a learned policy still work when the task changes?** A comparison of neuroevolution and PPO on a Flappy Bird style game.

[![Python CI](https://github.com/AbdullahSattorovv/neuroevolution-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AbdullahSattorovv/neuroevolution-lab/actions/workflows/ci.yml)

**[Live demo](https://abdullahsattorovv.github.io/neuroevolution-lab/)**

![The live demo](docs/demo.png)

## Findings

- Randomizing the gap size during training matters most: at a 180 px gap, solve rate rises from 43–45% to 98–100%.
- Extra input features did not help.
- Evolution needed fewer environment steps than PPO and coped better with a narrower gap.

| Training steps (gap 180) | 25k | 50k | 100k | 200k |
|---|---|---|---|---|
| Evolution | 90% | 91% | 100% | 100% |
| PPO | 0% | 57% | 96% | 100% |

## Run

```bash
python -m http.server                  # demo at localhost:8000
pip install -e ".[dev]"
python -m neat_flappy.study            # ablation study (delete docs/study_runs.json to rerun)
pytest && node --test tests/lab.test.js
```

## Limitations

One small game, different network sizes for the two methods, and no hyperparameter search.

## Credits

Core game physics and the NEAT baseline follow Tech With Tim's NEAT Flappy Bird.
