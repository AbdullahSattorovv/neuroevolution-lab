"""Fast headless simulator for controlled experiments (no pygame).

Same kinematics as ``game.py``, with box collisions instead of pixel masks, so scores
are not directly comparable to the pygame benchmark. The web demo uses these rules too.
"""

from __future__ import annotations

import random

OBSERVATIONS = {"baseline": 3, "extended": 4}


def observe(kind: str, y: float, vel: float, dx: float, top: float, bottom: float) -> tuple:
    if kind == "baseline":  # the original inputs: unsigned, unscaled, no velocity
        return (y, abs(y - top), abs(y - bottom))
    return ((top - y) / 200, (bottom - y) / 200, vel / 16, dx / 400)


def episode(net, kind: str, gap: float, seed, max_score: int = 50, noise: float = 0.0):
    """Run one rollout and return ``(score, steps)``.

    ``gap`` is a number, or a ``(low, high)`` range sampled per pipe.
    ``noise`` is the half-width of uniform height-sensor noise in pixels.
    """
    rng = random.Random(seed)
    sensor = random.Random(f"noise-{seed}")

    def new_pipe(x: int) -> list:
        g = rng.uniform(*gap) if isinstance(gap, tuple) else gap
        h = rng.randrange(50, 450)
        return [x, h, h + g, False]  # x, top edge, bottom edge, passed

    y = 350.0
    jump_v, t, score, steps = 0.0, 0, 0, 0
    pipes = [new_pipe(700)]
    limit = 200 + max_score * 130
    while score < max_score and steps < limit:
        steps += 1
        t += 1
        d = min(jump_v * t + 1.5 * t * t, 16)
        if d < 0:
            d -= 2
        prev_y, y = y, y + d
        p = pipes[1] if len(pipes) > 1 and 230 > pipes[0][0] + 104 else pipes[0]
        seen = y + sensor.uniform(-noise, noise) if noise else y
        obs = observe(kind, seen, y - prev_y, p[0] + 104 - 230, p[1], p[2])
        if net.activate(obs)[0] > 0.5:
            jump_v, t = -10.5, 0
        hit = y + 38 >= 730 or y < -50
        add = False
        for q in pipes:
            q[0] -= 5
            if q[0] < 298 and q[0] + 104 > 230 and (y < q[1] or y + 48 > q[2]):
                hit = True
            if not q[3] and q[0] < 230:
                q[3] = add = True
        if hit:
            break
        if add:
            score += 1
            pipes.append(new_pipe(600))
        pipes = [q for q in pipes if q[0] + 104 >= 0]
    return score, steps
