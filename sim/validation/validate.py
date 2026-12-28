#!/usr/bin/env python3
"""Validation harness for the clean-room Pac-Man engine.

Two jobs:

- ``extract`` builds a Board JSON at runtime from the user's own MAME session at displayed
  level 21. The board is derived from the video RAM tilemap and the decoded initial state.
  It is never committed; write it under gitignored ``data/`` or a temporary directory.
- ``replay`` steps ``killscreen_sim.Sim`` through a recorded per-frame route, one action per
  frame, and compares Pac-Man, ghosts, dots, score and lives with the recorded MAME states.

Clean-room note: real board data, recorded states and traces belong under gitignored
``data/`` or a temporary directory. Committed tests use a small synthetic board only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# Text tilemap layout for Pac-Man, matching games/pacman.toml. Kept here so the pure board
# mapping helper can be tested without importing the env package.
DEFAULT_TEXT_SPEC: dict[str, Any] = {
    "grid_address": 0x4040,
    "grid_stride": 32,
    "grid_width": 28,
    "grid_height": 31,
    "grid_row_offset": 1,
    "dot_tile": 0x10,
    "energizer_tile": 0x14,
    "empty_tile": 0x40,
    "extra_empty_tiles": (0xFC, 0xFD),
    "tile_x_offset": -2,
    "tile_y_offset": -1,
}

# Functional Pac-Man rules written for the board schema. These are not ROM tables or artwork.
TUNNEL: dict[str, int] = {
    "row": 14,
    "left_col": 0,
    "right_col": 27,
    "offscreen_pixels": 32,
}
NO_UP_TILES: list[list[int]] = [[12, 11], [15, 11], [12, 23], [15, 23]]
# Blinky, Pinky, Inky, Clyde scatter targets as (column, row). Columns increase to the left.
SCATTER_TARGETS: list[list[int]] = [[2, -4], [25, -4], [0, 31], [27, 31]]

GHOST_NAMES = ("blinky", "pinky", "inky", "clyde")

COMPARED_FIELDS: tuple[tuple[str, Callable[[dict[str, Any]], int]], ...] = (
    ("pacman_x", lambda s: s["pacman"]["x"]),
    ("pacman_y", lambda s: s["pacman"]["y"]),
    ("blinky_x", lambda s: s["ghosts"][0]["x"]),
    ("blinky_y", lambda s: s["ghosts"][0]["y"]),
    ("pinky_x", lambda s: s["ghosts"][1]["x"]),
    ("pinky_y", lambda s: s["ghosts"][1]["y"]),
    ("inky_x", lambda s: s["ghosts"][2]["x"]),
    ("inky_y", lambda s: s["ghosts"][2]["y"]),
    ("clyde_x", lambda s: s["ghosts"][3]["x"]),
    ("clyde_y", lambda s: s["ghosts"][3]["y"]),
    ("dots_eaten", lambda s: s["dots_eaten"]),
    ("score", lambda s: s["score"]),
    ("lives", lambda s: s["lives"]),
)

GHOST_STATUS_CODE = {
    "Alive": 0,
    "Eyes": 1,
    "EnteringHouse": 2,
    "LeavingHouse": 3,
    "ReturningHome": 3,
}


def _trace_getters() -> dict[str, Callable[[dict[str, Any]], int]]:
    getters: dict[str, Callable[[dict[str, Any]], int]] = {
        "score": lambda s: s["score"],
        "lives": lambda s: s["lives"],
        "level": lambda s: s["level"],
        "dots_eaten": lambda s: s["dots_eaten"],
        "dots_remaining": lambda s: s["dots_remaining"],
        "pacman_x": lambda s: s["pacman"]["x"],
        "pacman_y": lambda s: s["pacman"]["y"],
        "energizer_timer": lambda s: s["energizer_timer"],
        "mode_timer": lambda s: s["mode_timer"],
        "pacman_sprite": lambda s: s["pacman"]["sprite"],
        "death_flag": lambda s: s["death_flag"],
        "ghosts_eaten": lambda s: s["ghosts_eaten"],
        "ghost_dot_counter": lambda s: s["release"]["global_dot_counter"],
        "pinky_counter": lambda s: s["release"]["pinky_counter"],
        "inky_counter": lambda s: s["release"]["inky_counter"],
        "clyde_counter": lambda s: s["release"]["clyde_counter"],
        "died_in_level": lambda s: int(s["release"]["died_in_level"]),
        "home_timer": lambda s: s["release"]["home_timer"],
        "elroy1_flag": lambda s: int(s["elroy1"]),
        "elroy2_flag": lambda s: int(s["elroy2"]),
        "game_state": lambda s: s["game_state"],
        "level_substate": lambda s: s["level_substate"],
        "credits": lambda s: s["credits"],
    }
    for index, name in enumerate(GHOST_NAMES):
        getters[f"{name}_x"] = lambda s, i=index: s["ghosts"][i]["x"]
        getters[f"{name}_y"] = lambda s, i=index: s["ghosts"][i]["y"]
        getters[f"{name}_sprite"] = lambda s, i=index: s["ghosts"][i]["sprite"]
        getters[f"{name}_state"] = (
            lambda s, i=index: GHOST_STATUS_CODE[s["ghosts"][i]["status"]]
        )
        getters[f"{name}_frightened"] = (
            lambda s, i=index: int(s["ghosts"][i]["frightened"])
        )
    return getters


def board_from_maze(
    vram: bytes | bytearray | np.ndarray,
    state: dict[str, int],
    spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map a Pac-Man video RAM tilemap and decoded RAM state to the Board JSON schema."""
    cfg = dict(DEFAULT_TEXT_SPEC)
    if spec is not None:
        cfg.update({key: spec[key] for key in cfg if key in spec})

    width = int(cfg["grid_width"])
    height = int(cfg["grid_height"])
    stride = int(cfg["grid_stride"])
    row_offset = int(cfg["grid_row_offset"])
    dot_tile = int(cfg["dot_tile"])
    energizer_tile = int(cfg["energizer_tile"])
    empty_tile = int(cfg["empty_tile"])
    extra_empty = {int(v) for v in cfg["extra_empty_tiles"]}

    raw = bytes(vram)
    if len(raw) < stride * width:
        raise ValueError(f"vram has {len(raw)} bytes, need at least {stride * width}")

    def tile_code(col: int, row: int) -> int:
        return raw[col * stride + row + row_offset]

    house_coded: set[tuple[int, int]] = set()
    for col in range(width):
        for row in range(height):
            if tile_code(col, row) in extra_empty:
                house_coded.add((col, row))
    if not house_coded:
        raise ValueError("tilemap has no ghost house tiles")

    # 0xfc/0xfd also appear in the wall art outside the playable maze. The ghost house is the
    # connected component of those tiles that holds the ghosts that start inside it.
    components: list[set[tuple[int, int]]] = []
    unvisited = set(house_coded)
    while unvisited:
        start = unvisited.pop()
        component = {start}
        stack = [start]
        while stack:
            col, row = stack.pop()
            for neighbor in ((col + 1, row), (col - 1, row), (col, row + 1), (col, row - 1)):
                if neighbor in unvisited:
                    unvisited.remove(neighbor)
                    component.add(neighbor)
                    stack.append(neighbor)
        components.append(component)

    tx = int(cfg["tile_x_offset"])
    ty = int(cfg["tile_y_offset"])
    ghost_tiles: list[tuple[int, int]] = []
    for name in GHOST_NAMES:
        gx, gy = state.get(f"{name}_x"), state.get(f"{name}_y")
        if gx is not None and gy is not None:
            ghost_tiles.append(((int(gx) >> 3) + tx, (int(gy) >> 3) + ty))
    house_cells = next(
        (component for component in components if any(tile in component for tile in ghost_tiles)),
        None,
    )
    if house_cells is None:
        house_cells = max(components, key=len)

    min_col = min(col for col, _ in house_cells)
    max_col = max(col for col, _ in house_cells)
    min_row = min(row for _, row in house_cells)
    max_row = max(row for _, row in house_cells)

    door_row = min_row - 1
    exit_row = door_row - 1
    if exit_row < 0:
        raise ValueError("ghost house has no room for a door and exit above it")
    house_width = max_col - min_col + 1
    if house_width % 2 == 0:
        door_cols = [(min_col + max_col) // 2, (min_col + max_col + 1) // 2]
    else:
        door_cols = [(min_col + max_col) // 2]
    # Ghosts leave through the upper/right center column of the house, directly below the
    # exit tile where Blinky starts.
    door_col = door_cols[-1]
    door_cells = {(col, door_row) for col in door_cols}

    tiles: list[str] = []
    for row in range(height):
        for col in range(width):
            code = tile_code(col, row)
            if (col, row) in house_cells:
                tiles.append("house")
            elif (col, row) in door_cells:
                tiles.append("door")
            elif code == dot_tile:
                tiles.append("dot")
            elif code == energizer_tile:
                tiles.append("energizer")
            elif code == empty_tile:
                tiles.append("floor")
            else:
                tiles.append("wall")  # includes 0xfc/0xfd wall art outside the ghost house

    try:
        pacman_start = [int(state["pacman_x"]), int(state["pacman_y"])]
        ghost_starts = [
            [int(state[f"{name}_x"]), int(state[f"{name}_y"])] for name in GHOST_NAMES
        ]
    except KeyError as exc:
        raise KeyError(f"state is missing {exc.args[0]!r}") from exc

    return {
        "width": width,
        "height": height,
        "tiles": tiles,
        "tile_x_offset": int(cfg["tile_x_offset"]),
        "tile_y_offset": int(cfg["tile_y_offset"]),
        "pacman_start": pacman_start,
        "ghost_starts": ghost_starts,
        "ghost_house": {
            "door": [door_col, door_row],
            "exit": [door_col, exit_row],
            "min": [min_col, min_row],
            "max": [max_col, max_row],
        },
        "tunnel": dict(TUNNEL),
        "no_up_tiles": [list(cell) for cell in NO_UP_TILES],
        "scatter_targets": [list(cell) for cell in SCATTER_TARGETS],
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _safe_output_path(path: Path) -> Path:
    """Only allow real-board output under gitignored data/ or a temporary directory."""
    resolved = path.resolve()
    allowed = [(_repo_root() / "data").resolve(), Path(tempfile.gettempdir()).resolve()]
    for root in allowed:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise SystemExit(
        f"refusing to write real board data outside gitignored data/ or a temp dir: {path}"
    )


def extract_board(out: Path, *, seed: int = 3) -> dict[str, Any]:
    """Start a live MAME session at displayed level 21 and write its Board JSON."""
    from killscreen.env import KillscreenEnv
    from killscreen.pacman_start import start_at

    env = KillscreenEnv(
        "pacman",
        obs_mode="maze",
        sticky_action_prob=0,
        start_delay_max_frames=0,
        include_vram=True,
    )
    try:
        env.reset(seed=seed)
        start_at(env, 21)
        state = env.last_state
        vram = env.last_vram
        if vram is None:
            raise RuntimeError("env did not fetch video RAM")
        if state["level"] != 20:
            raise RuntimeError(f"expected raw level 20, got {state['level']}")
        text = env.game.text
        if text is None:
            raise RuntimeError("game definition has no [text] section")
        spec = {
            "grid_address": text.grid_address,
            "grid_stride": text.grid_stride,
            "grid_width": text.grid_width,
            "grid_height": text.grid_height,
            "grid_row_offset": text.grid_row_offset,
            "dot_tile": text.dot_tile,
            "energizer_tile": text.energizer_tile,
            "empty_tile": text.empty_tile,
            "extra_empty_tiles": tuple(text.extra_empty_tiles),
            "tile_x_offset": text.tile_x_offset,
            "tile_y_offset": text.tile_y_offset,
        }
        board = board_from_maze(vram, state, spec)
    finally:
        env.close()

    target = _safe_output_path(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(board, indent=2) + "\n")
    return board


def load_route(route_dir: Path) -> tuple[np.ndarray, list[str], np.ndarray]:
    states = np.load(route_dir / "states.npy", allow_pickle=True)
    keys = [str(key) for key in np.load(route_dir / "keys.npy", allow_pickle=True).tolist()]
    actions = np.load(route_dir / "actions.npy", allow_pickle=True)
    return states, keys, actions


def _sim_state(sim: Any) -> dict[str, Any]:
    raw = sim.state_json()
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"unexpected state_json result: {type(raw).__name__}")


def _step_result(sim: Any, action: int) -> dict[str, Any]:
    raw = sim.step(int(action), 1)
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return raw
    return {}


def route_start_state(states: np.ndarray, keys: list[str]) -> dict[str, Any]:
    """Frame-0 snapshot for a route whose first state is one boot frame in (level 1)."""
    column = {key: index for index, key in enumerate(keys)}
    row = np.asarray(states)[0]

    def value(name: str, default: int) -> int:
        return int(row[column[name]]) if name in column else default

    mode_timer = value("mode_timer", 1)
    return {
        "pacman_x": value("pacman_x", 0),
        "pacman_y": value("pacman_y", 0),
        "ghost_positions": [
            [value(f"{name}_x", 0), value(f"{name}_y", 0)] for name in GHOST_NAMES
        ],
        "mode_timer": mode_timer,
        "home_timer": value("home_timer", 1),
        "house_phase": 0,
        # A reset snapshot is already one boot frame into the game.
        "ghost_sprite_clock": 1 if mode_timer > 1 else 0,
        "pacman_sprite_phase": 5 if mode_timer > 1 else 4,
        "suppress_initial_sprite_frame": mode_timer > 1,
    }


def replay(
    board: dict[str, Any],
    states: np.ndarray,
    keys: list[str],
    actions: np.ndarray,
    *,
    level: int = 21,
    start_state: dict[str, Any] | None = None,
    random_directions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Replay one action per frame through killscreen_sim and compare with recorded states."""
    import killscreen_sim

    sim_class = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)
    if sim_class is None:
        raise RuntimeError("killscreen_sim has neither Sim nor PySim")

    column = {key: index for index, key in enumerate(keys)}
    missing = [field for field, _ in COMPARED_FIELDS if field not in column]
    if missing:
        raise KeyError(f"recorded route is missing fields: {', '.join(missing)}")

    if random_directions is not None:
        board = dict(board)
        flat = np.asarray(random_directions).reshape(-1)
        board["random_directions"] = [int(v) & 3 for v in flat.tolist()]
    if start_state is not None:
        if not hasattr(sim_class, "new_with_start"):
            raise RuntimeError("killscreen_sim binding does not expose new_with_start")
        sim = sim_class.new_with_start(
            json.dumps(board), level, json.dumps(start_state)
        )
    else:
        sim = sim_class(json.dumps(board), level)
    states = np.asarray(states)
    actions = np.asarray(actions).reshape(-1)
    if states.ndim != 2:
        raise ValueError(f"states must be 2-D, got shape {states.shape}")
    if len(states) < 1:
        raise ValueError("states is empty")

    field_stats: dict[str, dict[str, Any]] = {
        field: {"matches": 0, "total": 0, "first_divergence": None}
        for field, _ in COMPARED_FIELDS
    }
    exact_frames = 0
    first_divergence: dict[str, Any] | None = None
    done_frames: list[int] = []
    errors: list[dict[str, Any]] = []

    def compare(frame_index: int, sim_state: dict[str, Any]) -> None:
        nonlocal exact_frames, first_divergence
        row = states[frame_index]
        diffs: dict[str, dict[str, int]] = {}
        for field, getter in COMPARED_FIELDS:
            expected = int(row[column[field]])
            try:
                actual = int(getter(sim_state))
            except (KeyError, IndexError, TypeError) as exc:
                errors.append({"frame": frame_index, "field": field, "error": repr(exc)})
                actual = None
            stats = field_stats[field]
            stats["total"] += 1
            if actual == expected:
                stats["matches"] += 1
            else:
                if stats["first_divergence"] is None:
                    stats["first_divergence"] = {
                        "frame": frame_index,
                        "expected": expected,
                        "actual": actual,
                    }
                diffs[field] = {"expected": expected, "actual": actual}
        if not diffs:
            exact_frames += 1
        elif first_divergence is None:
            first_divergence = {"frame": frame_index, "fields": diffs}

    initial = _sim_state(sim)
    compare(0, initial)

    frame_rows = min(len(actions), len(states) - 1)
    for index in range(frame_rows):
        frame_index = index + 1
        try:
            result = _step_result(sim, int(actions[index]))
            if result.get("done"):
                done_frames.append(frame_index)
            sim_state = _sim_state(sim)
        except Exception as exc:  # Report the failing step instead of losing the trace.
            errors.append({"frame": frame_index, "action": int(actions[index]), "error": repr(exc)})
            break
        compare(frame_index, sim_state)

    frames_compared = field_stats["pacman_x"]["total"]
    for stats in field_stats.values():
        stats["rate"] = stats["matches"] / stats["total"] if stats["total"] else 0.0
    return {
        "level": level,
        "actions": int(len(actions)),
        "frames_compared": frames_compared,
        "exact_frames": exact_frames,
        "exact_frame_rate": exact_frames / frames_compared if frames_compared else 0.0,
        "fields": field_stats,
        "first_divergence": first_divergence,
        "done_frames": done_frames,
        "errors": errors,
    }


def replay_frame_trace(
    board: dict[str, Any],
    keys: list[str],
    states: np.ndarray,
    actions: np.ndarray,
    *,
    level: int,
    start_state: dict[str, Any] | None = None,
    random_directions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Replay a frame-level trace (one action per frame) and compare all trace fields."""
    import killscreen_sim

    sim_class = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)
    if sim_class is None:
        raise RuntimeError("killscreen_sim has neither Sim nor PySim")
    column = {key: index for index, key in enumerate(keys)}
    getters = _trace_getters()
    supported = [key for key in keys if key in getters]
    skipped = [key for key in keys if key not in getters]
    if random_directions is not None:
        board = dict(board)
        flat = np.asarray(random_directions).reshape(-1)
        board["random_directions"] = [int(v) & 3 for v in flat.tolist()]
    if start_state is not None:
        if not hasattr(sim_class, "new_with_start"):
            raise RuntimeError("binding does not expose new_with_start")
        sim = sim_class.new_with_start(json.dumps(board), level, json.dumps(start_state))
    else:
        sim = sim_class(json.dumps(board), level)
    states = np.asarray(states)
    actions = np.asarray(actions).reshape(-1)
    field_stats: dict[str, dict[str, Any]] = {
        key: {"matches": 0, "total": 0, "first_divergence": None} for key in supported
    }
    exact_frames = 0
    first_divergence: dict[str, Any] | None = None
    errors: list[dict[str, Any]] = []

    def compare(row_index: int, sim_state: dict[str, Any]) -> None:
        nonlocal exact_frames, first_divergence
        row = states[row_index]
        diffs: dict[str, dict[str, int]] = {}
        for key in supported:
            expected = int(row[column[key]])
            try:
                actual = int(getters[key](sim_state))
            except (KeyError, IndexError, TypeError) as exc:
                errors.append({"frame": row_index, "field": key, "error": repr(exc)})
                actual = None
            stats = field_stats[key]
            stats["total"] += 1
            if actual == expected:
                stats["matches"] += 1
            else:
                if stats["first_divergence"] is None:
                    stats["first_divergence"] = {
                        "frame": row_index,
                        "expected": expected,
                        "actual": actual,
                    }
                diffs[key] = {"expected": expected, "actual": actual}
        if not diffs:
            exact_frames += 1
        elif first_divergence is None:
            first_divergence = {"frame": row_index, "fields": diffs}

    compare(0, _sim_state(sim))
    frames = min(len(actions), len(states) - 1)
    for index in range(frames):
        frame_index = index + 1
        try:
            _step_result(sim, int(actions[index]))
            sim_state = _sim_state(sim)
        except Exception as exc:
            errors.append({"frame": frame_index, "action": int(actions[index]), "error": repr(exc)})
            break
        compare(frame_index, sim_state)
    frames_compared = field_stats[supported[0]]["total"] if supported else 0
    for stats in field_stats.values():
        stats["rate"] = stats["matches"] / stats["total"] if stats["total"] else 0.0
    return {
        "level": level,
        "frames_compared": frames_compared,
        "exact_frames": exact_frames,
        "exact_frame_rate": exact_frames / frames_compared if frames_compared else 0.0,
        "fields": field_stats,
        "skipped_fields": skipped,
        "first_divergence": first_divergence,
        "errors": errors,
    }


def replay_policy_trace(
    board: dict[str, Any],
    keys: list[str],
    states: np.ndarray,
    held: np.ndarray,
    *,
    level: int = 21,
    frames_per_step: int = 4,
    start_delay: int = 0,
    random_directions: np.ndarray | None = None,
) -> dict[str, Any]:
    """Replay a step-level policy trace.

    Each held action is applied for ``frames_per_step`` frames.
    """
    import killscreen_sim

    sim_class = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)
    if sim_class is None:
        raise RuntimeError("killscreen_sim has neither Sim nor PySim")

    column = {key: index for index, key in enumerate(keys)}
    getters = _trace_getters()
    supported = [key for key in keys if key in getters]
    skipped = [key for key in keys if key not in getters]
    if random_directions is not None:
        board = dict(board)
        flat = np.asarray(random_directions).reshape(-1)
        board["random_directions"] = [int(v) & 3 for v in flat.tolist()]
    sim = sim_class(json.dumps(board), level)
    states = np.asarray(states)
    held = np.asarray(held).reshape(-1)
    if states.ndim != 2:
        raise ValueError(f"states must be 2-D, got shape {states.shape}")
    if len(states) < 1:
        raise ValueError("states is empty")

    field_stats: dict[str, dict[str, Any]] = {
        key: {"matches": 0, "total": 0, "first_divergence": None} for key in supported
    }
    exact_frames = 0
    first_divergence: dict[str, Any] | None = None
    errors: list[dict[str, Any]] = []
    done_steps: list[int] = []

    def compare(row_index: int, sim_state: dict[str, Any]) -> None:
        nonlocal exact_frames, first_divergence
        row = states[row_index]
        diffs: dict[str, dict[str, int]] = {}
        for key in supported:
            expected = int(row[column[key]])
            try:
                actual = int(getters[key](sim_state))
            except (KeyError, IndexError, TypeError) as exc:
                errors.append({"step": row_index, "field": key, "error": repr(exc)})
                actual = None
            stats = field_stats[key]
            stats["total"] += 1
            if actual == expected:
                stats["matches"] += 1
            else:
                if stats["first_divergence"] is None:
                    stats["first_divergence"] = {
                        "step": row_index,
                        "expected": expected,
                        "actual": actual,
                    }
                diffs[key] = {"expected": expected, "actual": actual}
        if not diffs:
            exact_frames += 1
        elif first_divergence is None:
            first_divergence = {"step": row_index, "fields": diffs}

    if start_delay > 0:
        sim.step(0, int(start_delay))
    compare(0, _sim_state(sim))
    steps = min(len(held), len(states) - 1)
    for index in range(steps):
        step_index = index + 1
        try:
            raw = sim.step(int(held[index]), int(frames_per_step))
            result = json.loads(raw) if isinstance(raw, str) else (raw or {})
            if result.get("done"):
                done_steps.append(step_index)
            sim_state = _sim_state(sim)
        except Exception as exc:
            errors.append({"step": step_index, "action": int(held[index]), "error": repr(exc)})
            break
        compare(step_index, sim_state)

    frames_compared = field_stats[supported[0]]["total"] if supported else 0
    for stats in field_stats.values():
        stats["rate"] = stats["matches"] / stats["total"] if stats["total"] else 0.0
    return {
        "level": level,
        "steps_compared": steps,
        "states_compared": frames_compared,
        "exact_states": exact_frames,
        "exact_state_rate": exact_frames / frames_compared if frames_compared else 0.0,
        "fields": field_stats,
        "skipped_fields": skipped,
        "first_divergence": first_divergence,
        "done_steps": done_steps,
        "errors": errors,
    }


def print_report(report: dict[str, Any]) -> None:
    print(
        f"level {report['level']}: {report['frames_compared']} frames compared, "
        f"{report['exact_frames']} exact ({report['exact_frame_rate']:.2%})"
    )
    print(f"{'field':<12} {'match':>8} {'rate':>8}  first divergence")
    for field, stats in report["fields"].items():
        first = stats["first_divergence"]
        where = (
            f"frame {first['frame']} expected {first['expected']} got {first['actual']}"
            if first is not None
            else "-"
        )
        print(
            f"{field:<12} {stats['matches']:>4}/{stats['total']:<3} "
            f"{stats['rate']:>8.2%}  {where}"
        )
    first = report["first_divergence"]
    if first is None:
        print("first divergence: none")
    else:
        details = ", ".join(
            f"{field} expected {diff['expected']} got {diff['actual']}"
            for field, diff in first["fields"].items()
        )
        print(f"first divergence: frame {first['frame']}: {details}")
    if report["done_frames"]:
        print(f"sim reported done at frames: {report['done_frames'][:10]}")
    if report["errors"]:
        print(f"errors: {report['errors'][:5]}")


def print_trace_report(report: dict[str, Any]) -> None:
    compared = report.get("frames_compared", report.get("states_compared"))
    exact = report.get("exact_frames", report.get("exact_states"))
    rate = report.get("exact_frame_rate", report.get("exact_state_rate", 0.0))
    print(
        f"level {report['level']} trace: {compared} frames compared, "
        f"{exact} exact ({rate:.2%})"
    )
    print(f"{'field':<20} {'match':>8} {'rate':>8}  first divergence")
    for field, stats in report["fields"].items():
        first = stats["first_divergence"]
        where = (
            f"frame {first.get('frame', first.get('step'))} "
            f"expected {first['expected']} got {first['actual']}"
            if first is not None
            else "-"
        )
        print(
            f"{field:<20} {stats['matches']:>4}/{stats['total']:<4} "
            f"{stats['rate']:>8.2%}  {where}"
        )
    first = report["first_divergence"]
    if first is None:
        print("first divergence: none")
    else:
        details = ", ".join(
            f"{field} expected {diff['expected']} got {diff['actual']}"
            for field, diff in first["fields"].items()
        )
        print(
            f"first divergence: frame {first.get('frame', first.get('step'))}: {details}"
        )
    if report.get("skipped_fields"):
        print(f"skipped fields: {', '.join(report['skipped_fields'])}")
    if report.get("done_steps"):
        print(f"sim reported done at steps: {report['done_steps'][:10]}")
    if report["errors"]:
        print(f"errors: {report['errors'][:5]}")


def _default_route_dir() -> Path:
    data_root = Path(os.environ.get("KILLSCREEN_DATA", _repo_root().parent / "killscreen" / "data"))
    return data_root / "plans" / "routes_frames_plus" / "L21"


def _default_trace_path() -> Path:
    data_root = Path(os.environ.get("KILLSCREEN_DATA", _repo_root().parent / "killscreen" / "data"))
    return data_root / "sim" / "policy_death_720000.npz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="build a real Board JSON from a live MAME session")
    extract.add_argument("--out", type=Path, default=Path("data/sim/board_l21.json"))
    extract.add_argument("--seed", type=int, default=3)

    replay_cmd = sub.add_parser("replay", help="replay a recorded route against killscreen_sim")
    replay_cmd.add_argument("--board", type=Path, default=Path("data/sim/board_l21.json"))
    replay_cmd.add_argument("--route-dir", type=Path, default=_default_route_dir())
    replay_cmd.add_argument("--level", type=int, default=21)
    replay_cmd.add_argument("--json-out", type=Path, default=None)
    replay_cmd.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime-only 8192-entry frightened-turn candidate table (.npy)",
    )
    replay_cmd.add_argument(
        "--fresh-start",
        action="store_true",
        help="do not use the route frame-0 snapshot for level 1",
    )

    frame_cmd = sub.add_parser(
        "replay-frame-trace", help="replay a frame-level trace one action per frame"
    )
    frame_cmd.add_argument("--board", type=Path, default=Path("data/sim/board_l21.json"))
    frame_cmd.add_argument("--trace", type=Path, required=True)
    frame_cmd.add_argument("--level", type=int, required=True)
    frame_cmd.add_argument("--json-out", type=Path, default=None)
    frame_cmd.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime-only 8192-entry frightened-turn candidate table (.npy)",
    )

    trace_cmd = sub.add_parser(
        "replay-trace", help="replay a step-level policy trace with held actions"
    )
    trace_cmd.add_argument("--board", type=Path, default=Path("data/sim/board_l21.json"))
    trace_cmd.add_argument("--trace", type=Path, default=_default_trace_path())
    trace_cmd.add_argument("--level", type=int, default=21)
    trace_cmd.add_argument("--frames-per-step", type=int, default=4)
    trace_cmd.add_argument(
        "--start-delay",
        type=int,
        default=0,
        help="noop frames before the trace's initial state (default 0)",
    )
    trace_cmd.add_argument("--json-out", type=Path, default=None)
    trace_cmd.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime-only 8192-entry frightened-turn candidate table (.npy)",
    )

    args = parser.parse_args(argv)
    if args.command == "extract":
        board = extract_board(args.out, seed=args.seed)
        dots = sum(tile in ("dot", "energizer") for tile in board["tiles"])
        print(
            f"wrote {args.out} ({board['width']}x{board['height']}, {dots} dots/energizers, "
            f"house {board['ghost_house']})"
        )
        return 0

    board = json.loads(args.board.read_text())
    random_directions = (
        np.load(args.random_directions) if args.random_directions is not None else None
    )
    if args.command == "replay-frame-trace":
        trace = np.load(args.trace, allow_pickle=True)
        keys = [str(key) for key in trace["keys"].tolist()]
        states = np.asarray(trace["states"])
        actions = np.asarray(trace["actions"]).reshape(-1)
        start_state = None
        if "start_kind" in trace and str(trace["start_kind"]) == "snapshot":
            start_state = route_start_state(states, keys)
        report = replay_frame_trace(
            board,
            keys,
            states,
            actions,
            level=args.level,
            start_state=start_state,
            random_directions=random_directions,
        )
        print_trace_report(report)
        if args.json_out is not None:
            _safe_output_path(args.json_out).write_text(
                json.dumps(report, indent=2) + "\n"
            )
        return 0
    if args.command == "replay-trace":
        trace = np.load(args.trace, allow_pickle=True)
        keys = [str(key) for key in trace["keys"].tolist()]
        states = np.asarray(trace["states"])
        held = np.asarray(trace["held"]).reshape(-1)
        report = replay_policy_trace(
            board,
            keys,
            states,
            held,
            level=args.level,
            frames_per_step=args.frames_per_step,
            start_delay=args.start_delay,
            random_directions=random_directions,
        )
        print_trace_report(report)
        if args.json_out is not None:
            _safe_output_path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
        return 0
    states, keys, actions = load_route(args.route_dir)
    start_state = None
    if args.level == 1 and not args.fresh_start:
        start_state = route_start_state(states, keys)
    report = replay(
        board,
        states,
        keys,
        actions,
        level=args.level,
        start_state=start_state,
        random_directions=random_directions,
    )
    print_report(report)
    if args.json_out is not None:
        _safe_output_path(args.json_out).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
