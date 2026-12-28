"""Synthetic smoke test for the Donkey Kong simulator bindings.

Uses a tiny made-up scene, never real screen geometry. Requires the PyO3 module built from
sim/dkong/py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

killscreen_dkong_sim = pytest.importorskip("killscreen_dkong_sim")

HERE = Path(__file__).resolve().parent


def test_synthetic_scene_smoke() -> None:
    scene_text = (HERE / "synthetic_scene.json").read_text()
    scene = json.loads(scene_text)
    sim = killscreen_dkong_sim.PySim(scene_text)
    state = sim.state()

    assert state == json.loads(sim.state_json())
    assert state["frame"] == 0
    assert state["level"] == 1
    assert state["screen"] == "synthetic"
    assert state["lives"] == 3
    assert state["score"] == 0
    assert state["mario"]["x"] == scene["spawn"]["x"] * 256
    assert state["mario"]["y"] == scene["spawn"]["y"] * 256
    assert state["difficulty"] == 1

    result = json.loads(sim.step(2, 3))
    assert result["done"] is False
    after = sim.state()
    assert after["frame"] == 3
    assert after["mario"]["x"] == scene["spawn"]["x"] * 256 + 2 * 256
    assert after["mario"]["facing"] == "right"

    restored = killscreen_dkong_sim.PySim.from_json(scene_text, sim.state_json())
    assert restored.state() == after
    assert restored.state_json() == sim.state_json()


def test_bindings_reject_bad_scene_and_action() -> None:
    scene = json.loads((HERE / "synthetic_scene.json").read_text())
    bad = dict(scene)
    bad["platforms"] = []
    with pytest.raises(ValueError):
        killscreen_dkong_sim.PySim(json.dumps(bad))

    sim = killscreen_dkong_sim.PySim(json.dumps(scene))
    with pytest.raises(ValueError):
        sim.step(8, 1)
