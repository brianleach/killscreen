import copy
import json
from pathlib import Path

import pytest

killscreen_dkong_sim = pytest.importorskip("killscreen_dkong_sim")

SCENE = Path(__file__).resolve().parents[2] / "validation" / "synthetic_scene.json"


def scene_text() -> str:
    return SCENE.read_text()


def test_new_state_fields():
    sim = killscreen_dkong_sim.PySim(scene_text())
    state = sim.state()
    assert isinstance(state, dict)
    assert state == json.loads(sim.state_json())
    assert state["schema"] == 1
    assert state["level"] == 1
    assert state["lives"] == 3
    assert state["frame"] == 0
    assert state["phase"] == "playing"
    assert state["mario"]["x"] == 40 * 256
    assert state["mario"]["y"] == 100 * 256
    assert state["collected"] == [False, False, False]


def test_step_and_state_round_trip():
    text = scene_text()
    sim = killscreen_dkong_sim.PySim(text)
    result = json.loads(sim.step(2, 4))
    assert result == {"events": [], "done": False}
    assert sim.state()["frame"] == 4
    assert sim.state()["mario"]["x"] == 42 * 256

    restored = killscreen_dkong_sim.PySim.from_json(text, sim.state_json())
    assert restored.state_json() == sim.state_json()
    assert restored.state() == sim.state()

    with pytest.raises(ValueError):
        sim.step(8, 1)
    with pytest.raises(ValueError):
        killscreen_dkong_sim.PySim("{}")


def test_clone_and_copy_are_independent():
    text = scene_text()
    sim = killscreen_dkong_sim.PySim(text)
    cloned = sim.clone()
    copied = copy.copy(sim)
    sim.step(2, 6)
    assert sim.state()["frame"] == 6
    assert cloned.state()["frame"] == 0
    assert copied.state()["frame"] == 0
    assert json.loads(cloned.scene_json()) == json.loads(text)


def test_jump_and_rng_controls():
    sim = killscreen_dkong_sim.PySim(scene_text())
    sim.set_rng(1, 0, 2)
    first = json.loads(sim.step_frame(5))
    assert first["events"] == []
    result = json.loads(sim.step_frame(5))
    assert result["events"] == ["jumped"]
    state = sim.state()
    assert state["mario"]["jumping"] is True
    assert state["rng"]["frame_clock"] == 254
    assert state["rng"]["random"] == 2
