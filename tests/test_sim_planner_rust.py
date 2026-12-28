"""Synthetic tests for the Rust-accelerated simulator planner.

Small made-up boards and temporary synthetic routes only; no real maze or route data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("killscreen_sim")
import killscreen_sim  # noqa: E402

from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.sim_planner import FEATURE_KEYS, MazeGraph  # noqa: E402
from killscreen.sim_planner_rust import (  # noqa: E402
    RustRoutePlanner,
    _eaten_from_state,
    evaluate_seed,
    run_evaluation,
)

SIM_CLASS = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)


def _synthetic_board() -> dict:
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


def test_eaten_mask_matches_maze_dots() -> None:
    board = _synthetic_board()
    maze = MazeGraph(board)
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env.reset(seed=0)
    planner = RustRoutePlanner(env, None, board, seed=1, paths=4, retries=0)
    for _ in range(20):
        action = planner.choose(env._last_action)
        env.step(action)
        state = env.last_state
        eaten = _eaten_from_state(state, maze)
        assert len(maze.dots) - len(eaten) == state["dots_remaining"]
        assert len(eaten) == state["dots_eaten"]


def test_rust_planner_chooses_valid_actions_and_is_deterministic(tmp_path: Path) -> None:
    board = _synthetic_board()
    actions = [3] * 16 + [1] * 12 + [2] * 12 + [4] * 16
    _write_synthetic_route(tmp_path / "route", actions, board)

    def play(seed: int) -> list[int]:
        env = SimPacmanEnv(
            board,
            level=21,
            sticky_action_prob=0.25,
            start_delay_max_frames=30,
            obs_mode="maze",
        )
        env.reset(seed=seed)
        planner = RustRoutePlanner(
            env,
            tmp_path / "route",
            board,
            seed=seed,
            paths=6,
            retries=1,
            tiles=8,
            steps=8,
            replan=1,
        )
        chosen = []
        for _ in range(30):
            action = planner.choose(env._last_action)
            assert 0 <= action <= 4
            chosen.append(action)
            env.step(action)
            if env.last_state["lives"] == 0:
                break
        env.close()
        return chosen

    first = play(5)
    second = play(5)
    assert first == second
    assert first


def test_rust_planner_supports_route_actions_and_replan(tmp_path: Path) -> None:
    board = _synthetic_board()
    actions = [3] * 16 + [1] * 12 + [2] * 12 + [4] * 16
    _write_synthetic_route(tmp_path / "route", actions, board)
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.25,
        start_delay_max_frames=30,
        obs_mode="maze",
    )
    env.reset(seed=4)
    planner = RustRoutePlanner(
        env,
        tmp_path / "route",
        board,
        seed=4,
        paths=4,
        retries=0,
        tiles=6,
        steps=6,
        replan=2,
        route_actions=True,
    )
    for _ in range(20):
        action = planner.choose(env._last_action)
        assert 0 <= action <= 4
        env.step(action)
        if env.last_state["lives"] == 0:
            break
    assert planner.plans >= 1


def test_rust_evaluate_seed_and_summary(tmp_path: Path) -> None:
    board = _synthetic_board()
    actions = [3] * 16 + [1] * 12 + [2] * 12 + [4] * 16
    _write_synthetic_route(tmp_path / "route", actions, board)
    board_path = tmp_path / "board.json"
    board_path.write_text(json.dumps(board))
    result = evaluate_seed(
        0,
        board=board_path,
        route_dir=tmp_path / "route",
        max_steps=8,
        paths=3,
        retries=0,
        tiles=5,
        steps=6,
        obs_mode="maze",
    )
    for key in ("seed", "cleared", "lives_lost", "steps", "plans", "seconds_per_step"):
        assert key in result
    assert result["steps"] > 0
    summary = run_evaluation(
        [0, 1],
        workers=1,
        progress=False,
        board=board_path,
        route_dir=tmp_path / "route",
        max_steps=4,
        paths=2,
        retries=0,
        tiles=4,
        steps=4,
        obs_mode="maze",
    )
    assert summary["games"] == 2
    assert "zero_death_clears" in summary
    assert 0.0 <= summary["clear_rate"] <= 1.0


def test_candidates_cover_every_legal_first_move() -> None:
    board = _synthetic_board()
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env.reset(seed=0)
    planner = RustRoutePlanner(env, None, board, seed=2, paths=8, retries=0)
    state = env.last_state
    here = planner.maze.tile_index(int(state["pacman_x"]), int(state["pacman_y"]))
    remaining = planner.maze.dots - _eaten_from_state(state, planner.maze)
    paths, _ = planner._candidates(here, 0, state, remaining)
    first_moves = {planner._first_move(path, here) for path, _ in paths}
    assert set(planner.maze.next[here]) <= first_moves


def test_adaptive_rechecks_when_danger_threshold_is_high() -> None:
    board = _synthetic_board()
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.25,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env.reset(seed=3)
    planner = RustRoutePlanner(
        env,
        None,
        board,
        seed=3,
        paths=4,
        retries=0,
        tiles=6,
        steps=6,
        adaptive=True,
        danger_threshold=1e9,
        adaptive_trials=4,
    )
    for _ in range(5):
        action = planner.choose(env._last_action)
        assert 0 <= action <= 4
        env.step(action)
        if env.last_state["lives"] == 0:
            break
    assert planner.adaptive_plans > 0


def test_endgame_dots_triggers_adaptive_recheck() -> None:
    board = _synthetic_board()
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.25,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env.reset(seed=6)
    planner = RustRoutePlanner(
        env,
        None,
        board,
        seed=6,
        paths=4,
        retries=0,
        tiles=6,
        steps=6,
        adaptive=True,
        danger_threshold=-1e9,
        adaptive_trials=4,
        endgame_dots=1000,
    )
    for _ in range(3):
        action = planner.choose(env._last_action)
        assert 0 <= action <= 4
        env.step(action)
    assert planner.adaptive_plans > 0

    env.reset(seed=6)
    disabled = RustRoutePlanner(
        env,
        None,
        board,
        seed=6,
        paths=4,
        retries=0,
        tiles=6,
        steps=6,
        adaptive=True,
        danger_threshold=-1e9,
        adaptive_trials=4,
        endgame_dots=0,
    )
    for _ in range(3):
        action = disabled.choose(env._last_action)
        assert 0 <= action <= 4
        env.step(action)
    assert disabled.adaptive_plans == 0


def test_early_action_requires_moving_current_direction() -> None:
    class Maze:
        next = {10: {"left": 11}, 11: {"left": 12}, 12: {"left": 13, "down": 14}}

    edges = {(10, 11): "left", (11, 12): "left", (12, 13): "left", (12, 14): "down"}
    planner = object.__new__(RustRoutePlanner)
    planner.maze = Maze()
    planner._move_between = lambda a, b: edges.get((a, b))
    path = [10, 11, 12, 14]
    planner._live_state = {"pacman_dir": 3}
    assert planner._early_action(path, 0, 10) == "down"
    planner._live_state = {"pacman_dir": 2}
    assert planner._early_action(path, 0, 10) is None


def test_sim_env_exposes_pacman_direction() -> None:
    board = _synthetic_board()
    env = SimPacmanEnv(
        board,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env.reset(seed=0)
    assert env.last_state["pacman_dir"] in range(5)
    env.close()
