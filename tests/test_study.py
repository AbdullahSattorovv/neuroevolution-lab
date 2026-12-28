import json
import re
from pathlib import Path

from neat_flappy.sim import episode, observe
from neat_flappy.study import interval

ROOT = Path(__file__).resolve().parents[1]


class Never:
    def activate(self, _):
        return [0.0]


def test_simulator_is_deterministic_and_idle_agent_crashes():
    first = episode(Never(), "baseline", 200, seed=1)
    assert first == episode(Never(), "baseline", 200, seed=1)
    assert first[0] == 0


def test_observation_shapes():
    assert len(observe("baseline", 1, 2, 3, 4, 5)) == 3
    assert len(observe("extended", 1, 2, 3, 4, 5)) == 4


def test_interval_brackets_the_mean():
    mean, low, high = interval([0.0, 0.5, 1.0])
    assert low <= mean <= high


def test_web_demo_embeds_current_results():
    html = (ROOT / "index.html").read_text(encoding="utf-8")
    embedded = re.search(r'type="application/json">(.*?)</script>', html, re.S).group(1)
    assert json.loads(embedded) == json.loads((ROOT / "docs/study.json").read_text())
