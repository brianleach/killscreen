#!/usr/bin/env python3
"""Full-game deterministic route validation for the clean-room simulator.

Replays the per-frame route files L1..L20, then repeats L21 for boards 21..255
through ``killscreen_sim`` from a level-1 start, stopping at the level-256 kill
screen. Compares the final level, lives, score, death count and board
dot/energizer counts with a MAME replay result when supplied.

Clean-room note: routes, boards and kill-screen tiles are runtime data from the
user's own MAME session and must stay under gitignored ``data/`` or a temporary
directory. Never commit them.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import validate  # noqa: E402


def _safe_output(path: Path) -> Path:
    resolved = path.resolve()
    repo = HERE.parents[1]
    allowed = [(repo / "data").resolve(), Path(tempfile.gettempdir()).resolve()]
    for root in allowed:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise SystemExit(f"refusing to write real board data outside data/ or a temp dir: {path}")


def extract_kill_tiles(out: Path, *, seed: int = 0) -> list[str]:
    """Read the level-256 kill-screen tilemap from a live MAME session."""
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
        start_at(env, 256)
        vram = env.last_vram
        if vram is None:
            raise RuntimeError("env did not fetch video RAM")
        text = env.game.text
        if text is None:
            raise RuntimeError("game definition has no [text] section")
        width = int(text.grid_width)
        height = int(text.grid_height)
        stride = int(text.grid_stride)
        row_offset = int(text.grid_row_offset)
        tiles: list[str] = []
        for row in range(height):
            for col in range(width):
                code = int(vram[col * stride + row + row_offset])
                if code == int(text.dot_tile):
                    tiles.append("dot")
                elif code == int(text.energizer_tile):
                    tiles.append("energizer")
                elif code == int(text.empty_tile):
                    tiles.append("floor")
                else:
                    tiles.append("wall")
    finally:
        env.close()
    target = _safe_output(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(tiles) + "\n")
    return tiles


def _route_actions(path: Path) -> np.ndarray:
    return np.load(path).reshape(-1)


def replay_fullgame(
    board_path: Path,
    routes_dir: Path,
    *,
    kill_tiles_path: Path | None = None,
    random_directions_path: Path | None = None,
    l1_states_path: Path | None = None,
    l1_keys_path: Path | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    import killscreen_sim

    board = json.loads(board_path.read_text())
    if random_directions_path is not None:
        flat = np.asarray(np.load(random_directions_path)).reshape(-1)
        board["random_directions"] = [int(v) & 3 for v in flat.tolist()]
    if kill_tiles_path is not None:
        board["kill_screen_tiles"] = json.loads(kill_tiles_path.read_text())

    sim_class = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)
    if sim_class is None:
        raise RuntimeError("killscreen_sim has neither Sim nor PySim")

    start_state = None
    if l1_states_path is not None and l1_keys_path is not None:
        states = np.load(l1_states_path, allow_pickle=True)
        keys = [str(k) for k in np.load(l1_keys_path, allow_pickle=True).tolist()]
        start_state = validate.route_start_state(states, keys)
    if start_state is not None:
        if not hasattr(sim_class, "new_with_start"):
            raise RuntimeError("binding does not expose new_with_start")
        sim = sim_class.new_with_start(json.dumps(board), 1, json.dumps(start_state))
    else:
        sim = sim_class(json.dumps(board), 1)

    def step(action: int, frames: int = 1) -> dict[str, Any]:
        raw = sim.step(int(action), int(frames))
        return json.loads(raw) if isinstance(raw, str) else raw

    def get_state() -> dict[str, Any]:
        raw = sim.state_json()
        return json.loads(raw) if isinstance(raw, str) else raw

    def cleared_event(events: list[Any]) -> bool:
        return any(
            (isinstance(ev, str) and ev == "LevelCleared")
            or (isinstance(ev, dict) and "LevelCleared" in ev)
            for ev in events
        )

    deaths = 0
    t0 = time.time()

    def apply_route(level: int, target_raw: int, *, final: bool) -> dict[str, Any]:
        nonlocal deaths
        route = _route_actions(routes_dir / f"L{level}.npy")
        cleared = False
        for action in route:
            result = step(int(action), 1)
            for event in result.get("events", []):
                if (isinstance(event, str) and event == "PacmanDied") or (
                    isinstance(event, dict) and "PacmanDied" in event
                ):
                    deaths += 1
            if result.get("done") and cleared_event(result.get("events", [])):
                cleared = True
                break
        if not cleared:
            state = get_state()
            raise RuntimeError(
                f"route L{level} did not clear: raw={state['level']} "
                f"substate={state['level_substate']} dots={state['dots_eaten']} "
                f"lives={state['lives']}"
            )
        for _ in range(3000):
            result = step(0, 1)
            for event in result.get("events", []):
                if (isinstance(event, str) and event == "PacmanDied") or (
                    isinstance(event, dict) and "PacmanDied" in event
                ):
                    deaths += 1
            state = get_state()
            if (
                state["level"] == target_raw
                and state["level_substate"] == 3
                and state["dots_eaten"] == 0
            ):
                break
        else:
            raise RuntimeError(
                f"next level after L{level} never went live: {state['level']} "
                f"{state['level_substate']} {state['dots_eaten']}"
            )
        if not final:
            # scripts/pacman_routes.py settle(): one live frame before the next route.
            step(0, 1)
            state = get_state()
        return state

    for level in range(1, 21):
        state = apply_route(level, level, final=False)
        if verbose:
            print(
                f"L{level}: frame={state['frame']} raw={state['level']} "
                f"score={state['score']} lives={state['lives']}",
                flush=True,
            )

    for board_num in range(21, 256):
        final = board_num == 255
        state = apply_route(21, board_num, final=final)
        if verbose and (board_num == 21 or board_num % 20 == 0 or final):
            print(
                f"board {board_num}: frame={state['frame']} raw={state['level']} "
                f"sub={state['level_substate']} score={state['score']} "
                f"lives={state['lives']}",
                flush=True,
            )

    final_board = json.loads(sim.board_json())
    tiles = final_board["tiles"]
    dots = sum(tile == "dot" for tile in tiles)
    energizers = sum(tile == "energizer" for tile in tiles)
    result = {
        "reached": int(state["level"]) + 1,
        "lives": int(state["lives"]),
        "score": int(state["score"]),
        "deaths": int(deaths),
        "dots": int(dots),
        "energizers": int(energizers),
        "dots_eaten": int(state["dots_eaten"]),
        "dots_remaining": int(state["dots_remaining"]),
        "level_substate": int(state["level_substate"]),
        "frame": int(state["frame"]),
        "seconds": round(time.time() - t0, 1),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract-kill", help="extract kill-screen tiles from MAME")
    extract.add_argument("--out", type=Path, required=True)
    extract.add_argument("--seed", type=int, default=0)

    replay = sub.add_parser("replay", help="replay the full deterministic route")
    replay.add_argument("--board", type=Path, required=True)
    replay.add_argument("--routes", type=Path, required=True)
    replay.add_argument("--kill-tiles", type=Path, default=None)
    replay.add_argument("--random-directions", type=Path, default=None)
    replay.add_argument("--l1-states", type=Path, default=None)
    replay.add_argument("--l1-keys", type=Path, default=None)
    replay.add_argument("--expected", type=Path, default=None)
    replay.add_argument("--json-out", type=Path, default=None)
    replay.add_argument("--verbose", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "extract-kill":
        tiles = extract_kill_tiles(args.out, seed=args.seed)
        dots = sum(tile == "dot" for tile in tiles)
        energizers = sum(tile == "energizer" for tile in tiles)
        print(
            f"wrote {args.out} ({len(tiles)} tiles, {dots} dots, {energizers} energizers)"
        )
        return 0

    result = replay_fullgame(
        args.board,
        args.routes,
        kill_tiles_path=args.kill_tiles,
        random_directions_path=args.random_directions,
        l1_states_path=args.l1_states,
        l1_keys_path=args.l1_keys,
        verbose=args.verbose,
    )
    print(json.dumps(result, indent=2))
    if args.expected is not None:
        expected = json.loads(args.expected.read_text())
        keys = ("reached", "lives", "score", "deaths", "dots", "energizers")
        diffs = {
            key: {"mame": expected.get(key), "sim": result.get(key)}
            for key in keys
            if key in expected and expected.get(key) != result.get(key)
        }
        if diffs:
            print("MISMATCH vs MAME:", json.dumps(diffs))
            return 1
        print("MATCH vs MAME:", ", ".join(f"{key}={result[key]}" for key in keys))
    if args.json_out is not None:
        _safe_output(args.json_out).write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
