"""2x2 ablation: observation space x training domain randomization.

python -m neat_flappy.study            # train all runs (cached), then summarise
"""

from __future__ import annotations

import json
import random
import re
import sys
import tempfile
from pathlib import Path

import neat
import numpy as np

from neat_flappy.sim import OBSERVATIONS, episode

CONDITIONS = {
    "baseline_fixed": ("baseline", 200),
    "baseline_random": ("baseline", (150, 220)),
    "extended_fixed": ("extended", 200),
    "extended_random": ("extended", (150, 220)),
}
SEEDS = range(10)
GENERATIONS = 25
TEST_GAPS = (220, 200, 180, 160, 140)  # 140 is outside every training range
VALIDATION_SEED, TEST_SEED = 5_000, 10_000


def make_config(kind: str) -> neat.Config:
    text = Path("config-feedforward.txt").read_text()
    text = re.sub(r"num_inputs\s*=\s*\d+", f"num_inputs = {OBSERVATIONS[kind]}", text)
    text = re.sub(r"fitness_threshold\s*=\s*\d+", "fitness_threshold = 1000000000", text)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write(text)
    config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                         neat.DefaultSpeciesSet, neat.DefaultStagnation, fh.name)
    Path(fh.name).unlink()
    return config


def solve_rate(net, kind, gap, first_seed, episodes, noise=0.0) -> float:
    scores = [episode(net, kind, gap, first_seed + i, noise=noise)[0] for i in range(episodes)]
    return float(np.mean([s >= 50 for s in scores]))


def run(name: str, seed: int) -> dict:
    kind, gap = CONDITIONS[name]
    random.seed(seed)
    config = make_config(kind)
    generation = 0

    def evaluate(genomes, cfg):
        nonlocal generation
        generation += 1
        for _, genome in genomes:
            net = neat.nn.FeedForwardNetwork.create(genome, cfg)
            total = 0.0
            for k in range(3):  # every genome sees the same pipes within a generation
                score, steps = episode(net, kind, gap, seed * 1000 + generation * 10 + k, 20)
                total += 5 * score + 0.1 * steps
            genome.fitness = total / 3

    winner = neat.Population(config).run(evaluate, GENERATIONS)
    net = neat.nn.FeedForwardNetwork.create(winner, config)
    return {
        "condition": name,
        "seed": seed,
        "validation": solve_rate(net, kind, (150, 220), VALIDATION_SEED, 40),
        "test": {str(g): solve_rate(net, kind, g, TEST_SEED, 100) for g in TEST_GAPS},
        "noise": {str(n): solve_rate(net, kind, 200, TEST_SEED, 100, n) for n in (20, 40)},
        "network": {
            "inputs": list(net.input_nodes),
            "outputs": list(net.output_nodes),
            "nodes": [[k, bias, resp, links] for k, _, _, bias, resp, links in net.node_evals],
        },
    }


def interval(values: list[float]) -> list[float]:
    """Mean and 95% percentile bootstrap interval over training seeds."""
    rng = np.random.default_rng(0)
    arr = np.array(values)
    boots = rng.choice(arr, (10_000, len(arr))).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [round(float(v), 3) for v in (arr.mean(), lo, hi)]


def summarise(runs: list[dict]) -> dict:
    out = {"seeds": len(SEEDS), "generations": GENERATIONS, "conditions": {}, "champions": {}}
    for name, (kind, _) in CONDITIONS.items():
        rows = [r for r in runs if r["condition"] == name]
        out["conditions"][name] = {
            "test": {g: interval([r["test"][g] for r in rows]) for g in rows[0]["test"]},
            "noise": {n: interval([r["noise"][n] for r in rows]) for n in rows[0]["noise"]},
        }
        best = max(rows, key=lambda r: r["validation"])  # chosen on validation, never test
        out["champions"][name] = {"observation": kind, "seed": best["seed"],
                                  "test": best["test"], "network": best["network"]}
    return out


def main(budget: float = float("inf")) -> None:
    import time

    start = time.time()
    cache = Path("docs/study_runs.json")
    runs = json.loads(cache.read_text()) if cache.exists() else []
    done = {(r["condition"], r["seed"]) for r in runs}
    for seed in SEEDS:
        for name in CONDITIONS:
            if (name, seed) in done:
                continue
            if time.time() - start > budget:
                return
            runs.append(run(name, seed))
            cache.write_text(json.dumps(runs) + "\n")
            print(name, seed, runs[-1]["test"], round(time.time() - start), flush=True)
    Path("docs/study.json").write_text(json.dumps(summarise(runs), indent=1) + "\n")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else float("inf"))
