"""Held-out robustness benchmark: does a stricter training target generalize better?"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

from neat_flappy.game import Pipe
from neat_flappy.trainer import evaluate_network, load_network, train

HELD_OUT_SEED = 10_000  # far from every training seed
GAPS = (200, 180, 160)  # 200 is the training gap


def score_across_gaps(net, episodes: int = 40) -> dict[str, dict[str, float]]:
    """Evaluate one policy on unseen pipe sequences at several gap sizes."""
    original, out = Pipe.GAP, {}
    try:
        for gap in GAPS:
            Pipe.GAP = gap
            summary = evaluate_network(net, episodes=episodes, seed=HELD_OUT_SEED)
            out[str(gap)] = {
                "mean_score": summary.mean_score,
                "solve_rate": float(np.mean([e.score >= 50 for e in summary.episodes])),
            }
    finally:
        Pipe.GAP = original
    return out


def main(seeds: int = 5) -> None:
    base = Path("config-feedforward.txt").read_text()
    results: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        for threshold in (100, 1000):
            cfg = Path(tmp) / "config.txt"
            cfg.write_text(
                "\n".join(
                    f"fitness_threshold = {threshold}"
                    if line.startswith("fitness_threshold")
                    else line
                    for line in base.splitlines()
                )
            )
            runs = []
            for seed in range(seeds):
                model = Path(tmp) / "model.pickle"
                with contextlib.redirect_stdout(io.StringIO()):
                    train(cfg, generations=30, seed=seed, save_path=model,
                          max_steps_per_gen=5000)
                runs.append(score_across_gaps(load_network(model)))
                print(threshold, seed, runs[-1]["200"], flush=True)
            results[str(threshold)] = {
                gap: {k: float(np.mean([r[gap][k] for r in runs])) for k in runs[0][gap]}
                for gap in runs[0]
            }
    results["committed_model"] = score_across_gaps(load_network("best.pickle"))
    Path("docs/robustness.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
