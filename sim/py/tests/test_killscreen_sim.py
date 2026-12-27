import copy
import json

import killscreen_sim
import pytest


def synthetic_board():
    """A tiny synthetic board written for the test. Not a real maze layout."""
    width, height = 5, 4
    tiles = [
        "wall", "wall", "wall", "wall", "wall",
        "wall", "dot", "floor", "dot", "wall",
        "wall", "energizer", "dot", "floor", "wall",
        "wall", "wall", "wall", "wall", "wall",
    ]
    return {
        "width": width,
        "height": height,
        "tiles": tiles,
        "tile_x_offset": 0,
        "tile_y_offset": 0,
        "pacman_start": [12, 12],
        "ghost_starts": [[20, 12], [28, 12], [36, 12], [44, 12]],
        "ghost_house": {
            "door": [24, 8],
            "exit": [24, 4],
            "min": [16, 8],
            "max": [32, 16],
        },
        "tunnel": None,
        "no_up_tiles": [[2, 1]],
        "scatter_targets": [[0, 0], [4, 0], [4, 3], [0, 3]],
    }


def test_new_state_fields():
    board_json = json.dumps(synthetic_board())
    sim = killscreen_sim.PySim(board_json, 2)
    state = sim.state()
    assert isinstance(state, dict)
    assert state == json.loads(sim.state_json())
    assert state["level"] == 1
    assert state["lives"] == 3
    assert state["dots_remaining"] == 4
    assert state["frame"] == 0
    assert state["pacman"]["x"] == 12
    assert len(state["ghosts"]) == 4


def test_step_and_state_round_trip():
    board_json = json.dumps(synthetic_board())
    sim = killscreen_sim.PySim(board_json, 1)
    result = json.loads(sim.step(4, 4))
    assert result == {"events": ["DotEaten"], "done": False}
    assert sim.state()["frame"] == 4

    restored = killscreen_sim.PySim.from_json(board_json, sim.state_json())
    assert restored.state_json() == sim.state_json()
    assert restored.state() == sim.state()

    # Invalid actions are rejected with ValueError.
    with pytest.raises(ValueError):
        sim.step(5, 1)
    # Invalid boards are rejected with ValueError.
    bad = synthetic_board()
    bad["tiles"] = bad["tiles"][:-1]
    with pytest.raises(ValueError):
        killscreen_sim.PySim(json.dumps(bad), 1)


def test_clone_and_copy_are_independent():
    board_json = json.dumps(synthetic_board())
    sim = killscreen_sim.PySim(board_json, 1)
    cloned = sim.clone()
    copied = copy.copy(sim)
    sim.step(1, 8)
    assert sim.state()["frame"] == 8
    assert cloned.state()["frame"] == 0
    assert copied.state()["frame"] == 0
    assert json.loads(cloned.board_json()) == synthetic_board()


def test_plan_returns_action_list():
    board_json = json.dumps(synthetic_board())
    sim = killscreen_sim.PySim(board_json, 1)
    actions = json.loads(sim.plan(120, 32, 4))
    assert isinstance(actions, list)
    assert all(isinstance(a, int) and 0 <= a <= 4 for a in actions)
