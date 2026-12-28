"""Synthetic tests for the simulator-backed route planner.

These tests use small made-up boards and a synthetic route written to a temporary directory.
No real maze, board JSON, or route data is committed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("killscreen_sim")
import killscreen_sim  # noqa: E402

from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.sim_planner import (  # noqa: E402
    FEATURE_KEYS,
    MazeGraph,
    PacmanTracker,
    RouteData,
    SimRoutePlanner,
    _parse_seeds,
    evaluate_seed,
)

HERE = Path(__file__).resolve().parent
SYNTHETIC_BOARD = HERE.parent / "sim" / "validation" / "synthetic_board.json"
SIM_CLASS = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)


def _large_synthetic_board() -> dict:
    """A made-up 28x31 board large enough for the env's maze observation view."""
    width, height = 28, 31
    tiles = ["wall"] * (width * height)

    def put(col: int, row: int, tile: str) -> None:
        tiles[row * width + col] = tile

    for row in range(3, 28):
        for col in range(2, 26):
            put(col, row, "floor")
    for row in (5, 9, 13, 17, 21, 25):
        for col in range(4, 24):
            put(col, row, "dot")
    for col, row in ((4, 5), (23, 5), (4, 25), (23, 25)):
        put(col, row, "energizer")
    for row in range(14, 17):
        for col in range(12, 16):
            put(col, row, "house")
    put(14, 13, "door")
    put(14, 12, "floor")
    return {
        "width": width,
        "height": height,
        "tiles": tiles,
        "tile_x_offset": -2,
        "tile_y_offset": -1,
        "pacman_start": [60, 52],
        "ghost_starts": [[132, 116], [100, 124], [108, 124], [116, 124]],
        "ghost_house": {
            "door": [14, 13],
            "exit": [14, 12],
            "min": [12, 14],
            "max": [15, 16],
        },
        "tunnel": {
            "row": 14,
            "left_col": 0,
            "right_col": 27,
            "offscreen_pixels": 32,
        },
        "no_up_tiles": [],
        "scatter_targets": [[0, 0], [27, 0], [0, 30], [27, 30]],
    }


def _flat_state(raw: dict) -> dict[str, int]:
    ghosts = raw["ghosts"]
    state = {
        "pacman_x": int(raw["pacman"]["x"]),
        "pacman_y": int(raw["pacman"]["y"]),
        "dots_eaten": int(raw["dots_eaten"]),
        "mode_timer": int(raw["mode_timer"]),
        "level_substate": int(raw["level_substate"]),
        "death_flag": int(raw["death_flag"]),
    }
    for index, name in enumerate(("blinky", "pinky", "inky", "clyde")):
        ghost = ghosts[index]
        state[f"{name}_x"] = int(ghost["x"])
        state[f"{name}_y"] = int(ghost["y"])
        state[f"{name}_state"] = 0 if ghost.get("status", "Alive") == "Alive" else 1
        state[f"{name}_frightened"] = int(bool(ghost.get("frightened", False)))
    return state


def _write_synthetic_route(folder: Path, actions: list[int], board: dict) -> None:
    board_text = json.dumps(board)
    sim = SIM_CLASS(board_text, 21)
    keys = [key for key, _ in FEATURE_KEYS] + ["level_substate", "death_flag"]
    rows = [_flat_state(json.loads(sim.state_json()))]
    for action in actions:
        sim.step(action, 1)
        rows.append(_flat_state(json.loads(sim.state_json())))
    states = np.array([[row[key] for key in keys] for row in rows], dtype=np.int64)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "keys.npy", np.array(keys, dtype=object))
    np.save(folder / "states.npy", states)
    np.save(folder / "actions.npy", np.array(actions, dtype=np.int64))


def test_tracker_matches_sim_on_synthetic_board() -> None:
    board_text = SYNTHETIC_BOARD.read_text()
    board = json.loads(board_text)
    maze = MazeGraph(board)
    sim = SIM_CLASS(board_text, 21)
    state = json.loads(sim.state_json())
    tracker = PacmanTracker(state["pacman"], maze)
    actions = [3, 3, 3, 1, 1, 3, 2, 2, 4, 4, 0, 3, 1, 2]
    for frame, action in enumerate(actions):
        result = sim.step(action, 1)
        if "PacmanDied" in result:
            break
        tracker.frame_step(action)
        raw = json.loads(sim.state_json())
        pacman = raw["pacman"]
        assert (
            tracker.x,
            tracker.y,
            tracker.dir,
            tracker.desired,
            tracker.corner_from,
            tracker.normal_pattern,
            tracker.pause_frames,
        ) == (
            pacman["x"],
            pacman["y"],
            pacman["dir"],
            pacman["desired"],
            pacman["corner_from"],
            pacman["normal_pattern"],
            pacman["pause_frames"],
        ), f"frame {frame}"
        assert len(tracker.eaten) == raw["dots_eaten"]


def test_route_loader_matches_nearest_route_state(tmp_path: Path) -> None:
    board = _large_synthetic_board()
    actions = [3] * 12 + [1] * 8 + [2] * 8
    _write_synthetic_route(tmp_path / "route", actions, board)
    maze = MazeGraph(board)
    route = RouteData(tmp_path / "route", maze)
    assert route.run_tiles
    sim = SIM_CLASS(json.dumps(board), 21)
    for action in actions[:10]:
        sim.step(action, 1)
    state = _flat_state(json.loads(sim.state_json()))
    frame = route.match(state)
    assert frame is not None
    matches = route.matches(state, limit=2)
    assert matches and matches[0] == frame
    suffix = route.suffix(frame)
    assert suffix[0] == maze.tile_index(state["pacman_x"], state["pacman_y"])


def test_planner_syncs_tracker_and_chooses_valid_actions(tmp_path: Path) -> None:
    board = _large_synthetic_board()
    actions = [3] * 16 + [1] * 12 + [2] * 12 + [4] * 16
    _write_synthetic_route(tmp_path / "route", actions, board)
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.25,
        start_delay_max_frames=30,
        obs_mode="maze",
    )
    env.reset(seed=5)
    planner = SimRoutePlanner(
        env,
        tmp_path / "route",
        board,
        seed=3,
        paths=4,
        retries=0,
        tiles=6,
        steps=4,
        replan=1,
    )
    live_seen = 0
    for _ in range(40):
        state = env.last_state
        action = planner.choose(env._last_action)
        assert 0 <= action <= 4
        live = state["level_substate"] == 3 and not state["death_flag"]
        if live:
            live_seen += 1
            raw = json.loads(env._sim.state_json())
            pacman = raw["pacman"]
            tracker = planner._tracker
            assert tracker is not None
            assert (tracker.x, tracker.y, tracker.dir, tracker.desired) == (
                pacman["x"],
                pacman["y"],
                pacman["dir"],
                pacman["desired"],
            )
            assert len(tracker.eaten) == state["dots_eaten"]
        env.step(action)
        if state["lives"] == 0:
            break
    assert live_seen > 0


def test_evaluate_seed_returns_metrics_on_synthetic_board(tmp_path: Path) -> None:
    board = _large_synthetic_board()
    actions = [3] * 16 + [1] * 12 + [2] * 12 + [4] * 16
    _write_synthetic_route(tmp_path / "route", actions, board)
    board_path = tmp_path / "board.json"
    board_path.write_text(json.dumps(board))
    result = evaluate_seed(
        0,
        board=board_path,
        route_dir=tmp_path / "route",
        level=21,
        sticky=0.25,
        start_delay_max_frames=30,
        obs_mode="maze",
        max_steps=8,
        paths=3,
        retries=0,
        tiles=5,
        steps=8,
        replan=1,
        route_candidates=2,
        danger_weight=1.0,
    )
    for key in (
        "seed",
        "cleared",
        "lives_left",
        "lives_lost",
        "steps",
        "dots_eaten",
        "plans",
        "route_hits",
        "seconds",
        "seconds_per_step",
    ):
        assert key in result
    assert result["seed"] == 0
    assert result["steps"] > 0
    assert 0 <= result["lives_lost"] <= 3
    assert result["seconds_per_step"] > 0


def test_parse_seeds() -> None:
    assert _parse_seeds("720000-720002") == [720000, 720001, 720002]
    assert _parse_seeds("5,7,9") == [5, 7, 9]


def test_endgame_walk_targets_remaining_dots(tmp_path: Path) -> None:
    board = _large_synthetic_board()
    maze = MazeGraph(board)
    start = maze.tile_index(60, 52)
    assert start in maze.floor
    single = maze.distances_from(start)
    assert single[start] == 0
    assert single == maze.distances({start})
    remaining = sorted(maze.dots)[:3]
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env.reset(seed=0)
    planner = SimRoutePlanner(
        env,
        None,
        board,
        seed=1,
        paths=4,
        retries=0,
        tiles=20,
        steps=8,
    )
    path = planner._walk(
        start,
        "noop",
        maze.distances(set(remaining)),
        0.9,
        remaining=set(remaining),
    )
    assert path[0] == start
    assert any(tile in remaining for tile in path)


def test_default_ghost_penalty_and_previous_path(tmp_path: Path) -> None:
    board = _large_synthetic_board()
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env.reset(seed=0)
    planner = SimRoutePlanner(env, None, board, seed=2)
    assert planner.keep_previous is True
    assert planner.ghost_weight == 1.0
    tile = next(iter(planner.maze.floor))
    assert planner._ghost_penalty(tile, {tile: 0}) == 8.0
    assert planner._ghost_penalty(tile, {tile: 4}) == 4.0
    assert planner._ghost_penalty(tile, {tile: 8}) == 0.0
    assert planner._ghost_penalty(tile, None) == 0.0
