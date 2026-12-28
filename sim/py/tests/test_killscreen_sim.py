import copy
import json

import pytest

killscreen_sim = pytest.importorskip("killscreen_sim")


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


def test_rollout_engine_evaluates_paths_and_actions():
    board_json = json.dumps(synthetic_board())
    sim = killscreen_sim.PySim(board_json, 1)
    config = json.dumps(
        {
            "steps": 3,
            "sticky_prob": 0.25,
            "trials": 3,
            "seed": 11,
            "common_random": True,
            "last_action": 0,
        }
    )
    # Tile 6 is Pac-Man's start tile (col 1, row 1); tile 7 is the floor to its left.
    result = sim.evaluate_paths([[6, 7], [6]], config)
    assert set(result) == {"scores", "best"}
    assert len(result["scores"]) == 2
    assert len(result["scores"][0]["outcomes"]) == 3
    assert result["best"] in (0, 1)
    repeated = sim.evaluate_paths([[6, 7], [6]], config)
    assert repeated == result

    actions = sim.evaluate_actions([[3, 3, 3], [0, 0, 0]], config)
    assert len(actions["scores"]) == 2
    assert all(0.0 <= score["death_rate"] <= 1.0 for score in actions["scores"])

    path_outcome = sim.rollout_path([6, 7], config)
    for key in ("value", "died", "cleared", "steps", "dots", "end_distance"):
        assert key in path_outcome
    action_outcome = sim.rollout_actions([3, 3, 3], config)
    assert "died" in action_outcome


def test_rollout_engine_matches_state_json_engine():
    board_json = json.dumps(synthetic_board())
    sim = killscreen_sim.PySim(board_json, 1)
    engine = killscreen_sim.PyRolloutEngine(board_json)
    config = json.dumps({"steps": 2, "sticky_prob": 0.0, "trials": 1, "seed": 3})
    from_sim = sim.evaluate_paths([[6, 7]], config)
    from_json = engine.evaluate_paths(sim.state_json(), [[6, 7]], config)
    assert from_sim == from_json
    assert json.loads(engine.board_json()) == json.loads(board_json)


def test_rollout_detects_death_and_rejects_bad_config():
    board = synthetic_board()
    board_json = json.dumps(board)
    sim = killscreen_sim.PySim(board_json, 1)
    state = sim.state()
    state["ghosts"][0]["x"] = state["pacman"]["x"]
    state["ghosts"][0]["y"] = state["pacman"]["y"]
    state["ghosts"][0]["in_house"] = False
    state["ghosts"][0]["status"] = "Alive"
    doomed = killscreen_sim.PySim.from_json(board_json, json.dumps(state))
    config = json.dumps({"steps": 4, "sticky_prob": 0.0, "death_penalty": 50.0})
    outcome = doomed.rollout_path([6, 7], config)
    assert outcome["died"] is True
    assert outcome["value"] < -40.0
    with pytest.raises(ValueError):
        doomed.rollout_path([6, 7], "{not json")
