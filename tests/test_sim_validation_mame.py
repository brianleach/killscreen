"""Synthetic tests for the MAME closed-loop planner validation harness."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("killscreen_sim")
import killscreen_sim  # noqa: E402

from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.sim_planner import FEATURE_KEYS  # noqa: E402
from killscreen.sim_planner_rust import RustRoutePlanner  # noqa: E402

HERE = Path(__file__).resolve().parent
VALIDATION = HERE.parent / "sim" / "validation"
sys.path.insert(0, str(VALIDATION))
import validate_planner_mame as harness  # noqa: E402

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
        "ghost_house": {
            "door": [14, 13],
            "exit": [14, 12],
            "min": [12, 14],
            "max": [15, 16],
        },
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


def _write_routes(root: Path, board: dict) -> None:
    for level in (1, 2):
        _write_route(root / f"L{level}", board, level)


def _planner_kwargs() -> dict:
    return {
        "sticky": 0.25,
        "start_delay_max_frames": 0,
        "obs_mode": "maze",
        "max_steps": 400,
        "paths": 1,
        "retries": 0,
        "tiles": 2,
        "steps": 1,
    }


def _make_planner(mirror: SimPacmanEnv, board: dict, seed: int):
    def make(route_dir: Path) -> RustRoutePlanner:
        return RustRoutePlanner(
            mirror,
            route_dir,
            board,
            seed=seed,
            sticky=0.25,
            paths=1,
            retries=0,
            tiles=2,
            steps=1,
            adaptive=False,
        )

    return make


def test_common_state_fields_only_scalar_shared_fields() -> None:
    fields = harness.common_state_fields(
        {"score": 1, "lives": 3, "_eaten_mask": (1, 2), "credits": 0, "name": "x"},
        {"score": 1, "lives": 2, "_eaten_mask": (), "extra": 4, "name": "y"},
    )
    assert fields == ["lives", "score"]


def test_parse_seeds_and_levels() -> None:
    assert harness.parse_seeds("720000-720002,9") == [720000, 720001, 720002, 9]
    assert harness.parse_levels("1,5-7") == [1, 5, 6, 7]


def test_closed_loop_matches_sticky_mame_and_switches_routes(tmp_path: Path) -> None:
    board = _one_dot_board()
    root = tmp_path / "sim_routes"
    _write_routes(root, board)
    fake_mame = SimPacmanEnv(
        board,
        level=1,
        sticky_action_prob=0.25,
        start_delay_max_frames=0,
        obs_mode="maze",
        end_on_level_clear=False,
    )
    mirror = SimPacmanEnv(
        board,
        level=1,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
        end_on_level_clear=False,
    )
    fake_mame.reset(seed=5)
    mirror.reset(seed=5)
    try:
        result = harness.play_closed_loop(
            fake_mame,
            mirror,
            make_planner=_make_planner(mirror, board, 5),
            route_dir_for=lambda level: root / f"L{level}",
            start_level=1,
            stop_level=2,
            max_steps=400,
        )
    finally:
        mirror.close()
        fake_mame.close()
    assert [row["level"] for row in result["levels"]] == [1, 2]
    assert all(row["cleared"] for row in result["levels"])
    assert [row["lives_lost"] for row in result["levels"]] == [0, 0]
    assert result["initial_match"] is True
    assert result["exact_state_rate"] == 1.0
    assert result["mismatched_steps"] == 0
    assert result["first_mismatch"] is None
    assert all(row["exact_state_rate"] == 1.0 for row in result["levels"])
    assert all(row["mismatched_steps"] == 0 for row in result["levels"])
    assert all(row["mismatch_substates"] == {} for row in result["levels"])
    assert sum(row["states_compared"] for row in result["levels"]) == result[
        "states_compared"
    ]
    assert sum(row["exact_states"] for row in result["levels"]) == result["exact_states"]
    assert result["transitions"][0] == {
        "from_level": 1,
        "to_level": 2,
        "from_route_dir": str(root / "L1"),
        "to_route_dir": str(root / "L2"),
    }
    assert result["transitions"][1]["from_level"] == 2
    assert result["transitions"][1]["to_level"] == 3
    assert result["transitions"][1]["from_route_dir"] == str(root / "L2")


def test_closed_loop_records_first_mismatch_and_stops(tmp_path: Path) -> None:
    board = _one_dot_board()
    root = tmp_path / "sim_routes"
    _write_routes(root, board)

    class DriftingMame(SimPacmanEnv):
        def step(self, action: int):
            out = super().step(action)
            self._prev_state["score"] += 1
            return out

    fake_mame = DriftingMame(
        board,
        level=1,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
        end_on_level_clear=False,
    )
    mirror = SimPacmanEnv(
        board,
        level=1,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
        end_on_level_clear=False,
    )
    fake_mame.reset(seed=1)
    mirror.reset(seed=1)
    try:
        result = harness.play_closed_loop(
            fake_mame,
            mirror,
            make_planner=_make_planner(mirror, board, 1),
            route_dir_for=lambda level: root / f"L{level}",
            start_level=1,
            stop_level=1,
            max_steps=20,
            stop_on_mismatch=True,
        )
    finally:
        mirror.close()
        fake_mame.close()
    assert result["stopped_on_mismatch"] is True
    assert result["steps"] == 1
    assert result["mismatched_steps"] == 1
    assert result["first_mismatch"]["step"] == 1
    diff = result["first_mismatch"]["fields"]["score"]
    assert diff["mame"] == diff["sim"] + 1
    assert result["fields"]["score"]["first_mismatch"] == {
        "step": 1,
        "mame": diff["mame"],
        "sim": diff["sim"],
    }
    assert result["levels"][-1]["cleared"] is False
    assert result["levels"][-1]["states_compared"] == 2
    assert result["levels"][-1]["exact_states"] == 1
    assert result["levels"][-1]["exact_state_rate"] == 0.5
    assert result["levels"][-1]["mismatched_steps"] == 1
    assert result["levels"][-1]["mismatch_substates"] == {"3": 1}


def test_a_closed_loop_without_a_stop_level_reports_the_level_it_ended_on(tmp_path: Path) -> None:
    board = _one_dot_board()
    root = tmp_path / "sim_routes"
    _write_routes(root, board)
    settings = {"level": 1, "sticky_action_prob": 0.0, "start_delay_max_frames": 0}
    fake_mame = SimPacmanEnv(board, obs_mode="maze", end_on_level_clear=False, **settings)
    mirror = SimPacmanEnv(board, obs_mode="maze", end_on_level_clear=False, **settings)
    fake_mame.reset(seed=5)
    mirror.reset(seed=5)
    try:
        result = harness.play_closed_loop(
            fake_mame,
            mirror,
            make_planner=_make_planner(mirror, board, 5),
            route_dir_for=lambda level: root / f"L{level}",
            start_level=1,
            stop_level=None,
            max_steps=70,
        )
    finally:
        mirror.close()
        fake_mame.close()
    assert [(row["level"], row["cleared"]) for row in result["levels"]] == [(1, True), (2, False)]
    assert sum(row["states_compared"] for row in result["levels"]) == result["states_compared"]
