"""Synthetic tests for the multi-level simulator planner harness."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("killscreen_sim")
import killscreen_sim  # noqa: E402

from killscreen.sim_fullgame import (  # noqa: E402
    evaluate_level_seed,
    evaluate_levels,
    route_dir_for_level,
    run_multilevel_episode,
)
from killscreen.sim_planner import FEATURE_KEYS  # noqa: E402

SIM_CLASS = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)


def _one_dot_board() -> dict:
    width, height = 28, 31
    tiles = ["wall"] * (width * height)

    def put(col: int, row: int, tile: str) -> None:
        tiles[row * width + col] = tile

    for col in (4, 5, 6):
        put(col, 5, "floor")
    put(6, 5, "dot")
    for row in range(14, 17):
        for col in range(12, 16):
            put(col, row, "house")
    put(14, 13, "door")
    put(14, 12, "floor")

    def pix(col: int, row: int) -> list[int]:
        return [(col + 2) * 8 + 4, (row + 1) * 8 + 4]

    return {
        "width": width,
        "height": height,
        "tiles": tiles,
        "tile_x_offset": -2,
        "tile_y_offset": -1,
        "pacman_start": pix(5, 5),
        "ghost_starts": [pix(14, 12), pix(14, 15), pix(12, 15), pix(15, 15)],
        "ghost_house": {"door": [14, 13], "exit": [14, 12], "min": [12, 14], "max": [15, 16]},
        "tunnel": {"row": 14, "left_col": 0, "right_col": 27, "offscreen_pixels": 32},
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


def _write_route(folder: Path, board: dict, level: int) -> None:
    keys = [key for key, _ in FEATURE_KEYS] + ["level_substate", "death_flag"]
    sim = SIM_CLASS(json.dumps(board), level)
    row = _flat_state(json.loads(sim.state_json()))
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "keys.npy", np.array(keys, dtype=object))
    np.save(folder / "states.npy", np.array([[row[key] for key in keys]], dtype=np.int64))
    np.save(folder / "actions.npy", np.array([3], dtype=np.int64))


def _write_routes(root: Path) -> None:
    board = _one_dot_board()
    for level in (1, 2):
        _write_route(root / f"L{level}", board, level)


def _planner_kwargs(planner: str = "python") -> dict:
    kwargs = {
        "planner": planner,
        "sticky": 0.0,
        "start_delay_max_frames": 0,
        "obs_mode": "maze",
        "max_steps": 400,
        "paths": 1,
        "retries": 0,
        "tiles": 2,
        "steps": 1,
    }
    if planner == "rust":
        kwargs["planner_options"] = {"adaptive": False}
    return kwargs


def test_route_dir_for_level_maps_lower_and_l21_plus(tmp_path: Path) -> None:
    root = tmp_path / "sim_routes"
    l21 = tmp_path / "routes_frames_plus" / "L21"
    assert route_dir_for_level(1, root) == root / "L1"
    assert route_dir_for_level(20, root) == root / "L20"
    assert route_dir_for_level(21, root) == l21
    assert route_dir_for_level(22, root) == l21
    explicit = tmp_path / "explicit_l21"
    assert route_dir_for_level(21, root, explicit) == explicit
    assert route_dir_for_level(23, root, explicit) == explicit


@pytest.mark.parametrize("planner", ("python", "rust"))
def test_evaluate_level_seed_reports_requested_metrics(tmp_path: Path, planner: str) -> None:
    board = _one_dot_board()
    root = tmp_path / "sim_routes"
    _write_routes(root)
    result = evaluate_level_seed(
        7,
        board=board,
        route_dir=root / "L1",
        level=1,
        **_planner_kwargs(planner),
    )
    for key in (
        "level",
        "seed",
        "route_dir",
        "cleared",
        "lives_left",
        "lives_lost",
        "zero_death_clear",
        "steps",
        "seconds",
        "seconds_per_step",
        "plans",
        "route_hits",
        "terminated",
        "truncated",
    ):
        assert key in result
    assert result["planner"] == planner
    assert result["cleared"] is True
    assert result["zero_death_clear"] is True
    assert result["lives_lost"] == 0
    assert result["steps"] > 0


@pytest.mark.parametrize("planner", ("python", "rust"))
def test_evaluate_levels_aggregates_and_parallel_workers(tmp_path: Path, planner: str) -> None:
    board = _one_dot_board()
    root = tmp_path / "sim_routes"
    _write_routes(root)
    summary = evaluate_levels(
        [1, 2],
        [1, 2],
        board=board,
        routes_root=root,
        workers=2,
        **_planner_kwargs(planner),
    )
    assert summary["planner"] == planner
    assert set(summary["levels"]) == {1, 2}
    assert len(summary["results"]) == 4
    for level in (1, 2):
        stats = summary["levels"][level]
        assert stats["games"] == 2
        assert stats["cleared"] == 2
        assert stats["clear_rate"] == 1.0
        assert stats["mean_lives_lost"] == 0.0
        assert stats["zero_death_clears"] == 2
        assert stats["mean_steps"] > 0
        assert stats["mean_seconds"] >= 0.0


@pytest.mark.parametrize("planner", ("python", "rust"))
def test_multilevel_episode_switches_route_dir_across_levels(tmp_path: Path, planner: str) -> None:
    board = _one_dot_board()
    root = tmp_path / "sim_routes"
    _write_routes(root)
    result = run_multilevel_episode(
        5,
        board=board,
        routes_root=root,
        start_level=1,
        stop_level=2,
        **_planner_kwargs(planner),
    )
    assert result["planner"] == planner
    assert result["start_level"] == 1
    assert result["stop_level"] == 2
    assert [row["level"] for row in result["levels"]] == [1, 2]
    assert all(row["cleared"] for row in result["levels"])
    assert [row["lives_lost"] for row in result["levels"]] == [0, 0]
    assert [row["zero_death_clear"] for row in result["levels"]] == [True, True]
    assert result["transitions"][0] == {
        "from_level": 1,
        "to_level": 2,
        "from_route_dir": str(root / "L1"),
        "to_route_dir": str(root / "L2"),
    }
    assert result["transitions"][1]["from_level"] == 2
    assert result["transitions"][1]["to_level"] == 3
    assert result["transitions"][1]["from_route_dir"] == str(root / "L2")


def test_cli_rust_planner_writes_summary(tmp_path: Path) -> None:
    from killscreen.sim_fullgame import main

    board = _one_dot_board()
    board_path = tmp_path / "board.json"
    board_path.write_text(json.dumps(board))
    root = tmp_path / "sim_routes"
    _write_routes(root)
    out = tmp_path / "summary.json"
    assert (
        main(
            [
                "--board",
                str(board_path),
                "--routes-root",
                str(root),
                "--planner",
                "rust",
                "--levels",
                "1",
                "--seeds",
                "1",
                "--workers",
                "1",
                "--sticky",
                "0.0",
                "--start-delay-max-frames",
                "0",
                "--max-steps",
                "400",
                "--paths",
                "1",
                "--retries",
                "0",
                "--tiles",
                "2",
                "--steps",
                "1",
                "--no-adaptive",
                "--json-out",
                str(out),
            ]
        )
        == 0
    )
    summary = json.loads(out.read_text())
    assert summary["planner"] == "rust"
    assert summary["levels"]["1"]["cleared"] == 1
