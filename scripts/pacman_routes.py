"""Record and replay Pac-Man routes for a deterministic run to the kill screen.

A route is the per-frame action sequence the planner took on one board with sticky actions off
and no start delay. `record` asks the planner for a route at one level; `replay` plays the routes
L1.npy through L20.npy from the boot and repeats L21.npy for boards 21 through 255, stopping when
the game reaches level 256 (the kill screen). Routes are derived from the ROM through MAME: keep
them under `data/`, which git ignores, and never commit them.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms python scripts/pacman_routes.py record --level 21 --seed 3 \
      --out data/routes/L21.npy
  KILLSCREEN_ROM_PATH=/path/to/roms python scripts/pacman_routes.py replay --routes data/routes
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

from killscreen.env import KillscreenEnv
from killscreen.pacman_start import DOTS_EATEN, GAME_STATE, LEVEL, LEVEL_SUBSTATE, start_at
from killscreen.planner import Planner

READS = [(LEVEL, 1), (DOTS_EATEN, 1), (LEVEL_SUBSTATE, 1), (GAME_STATE, 1)]
KILLSCREEN = 255  # raw level; displayed level 256
FIRST_REPEATED = 21


def route_chunks(route: np.ndarray) -> list[tuple[int, int]]:
    """Runs of one action in a route, as (action, frames)."""
    return [(int(a), len(list(g))) for a, g in itertools.groupby(route.tolist())]


def record(level: int, seed: int, out: Path, max_steps: int) -> dict:
    env = KillscreenEnv("pacman", obs_mode="maze", sticky_action_prob=0, start_delay_max_frames=0)
    env.reset(seed=0)
    if level != 1:
        start_at(env, level)
    planner = Planner(env, seed=seed)
    frames: list[int] = []
    result = "timeout"
    t0 = time.time()
    for _ in range(max_steps):
        state = env.last_state
        live = state["level_substate"] == 3 and not state["death_flag"]
        last = env._last_action
        wanted = planner.choose(last) if live else 0
        if live and planner.scores is not None:
            frames.append(last)
        _, _, _, _, info = env.step(wanted)
        frames.extend([wanted] * env.frame_skip)
        state = env.last_state
        if info["level"] > level - 1 or (
            state["dots_eaten"] == 244 and state["level_substate"] != 3
        ):
            result = "cleared"
            break
        if info["lives"] == 0:
            result = "ended"
            break
    env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.array(frames, dtype=np.int64))
    return {
        "level": level,
        "seed": seed,
        "result": result,
        "lives": info["lives"],
        "score": info["score"],
        "frames": len(frames),
        "seconds": round(time.time() - t0, 1),
        "out": str(out),
    }


def live_at(env: KillscreenEnv, raw: int, frames: int = 4000) -> bool:
    for _ in range(frames):
        (level, eaten, substate, game), _, _ = env._bridge.step(
            "noop", 1, reads=READS, pixels=False
        )
        if level == raw and eaten == 0 and substate == 3 and game == 3:
            return True
    return False


def settle(env: KillscreenEnv) -> None:
    """Take the state one frame into live play, as start_at does after a jump."""
    env._bridge.step("noop", 1, pixels=False)
    values, pixels, vram = env._bridge.step(
        "noop", 0, reads=env._reads, range_read=env._range_read, pixels=False
    )
    env._begin(values, pixels, vram, {key: 0 for key in env.game.counters})


def apply_route(
    env: KillscreenEnv, chunks: list[tuple[int, int]], raw: int, names: list[str]
) -> bool:
    for action, count in chunks:
        (level, eaten, substate, _), _, _ = env._bridge.step(
            names[action], count, reads=READS, pixels=False
        )
        if level > raw or (eaten == 244 and substate != 3):
            return True
    return False


def replay(routes: Path, start_level: int) -> dict:
    env = KillscreenEnv("pacman", obs_mode="maze", sticky_action_prob=0, start_delay_max_frames=0)
    env.reset(seed=0)
    if start_level != 1:
        start_at(env, start_level)
    names = env.game.action_names()
    loaded = {level: route_chunks(np.load(routes / f"L{level}.npy")) for level in range(1, 22)}
    t0 = time.time()
    deaths = 0
    lives = env.last_state["lives"]
    # Levels up to 20 each have their own route.
    for level in range(start_level, FIRST_REPEATED):
        raw = level - 1
        if not apply_route(env, loaded[level], raw, names):
            raise RuntimeError(f"route L{level} did not clear level {level}")
        if not live_at(env, raw + 1):
            raise RuntimeError(f"level {level + 1} never started")
        settle(env)
        lives = env.last_state["lives"]
        if level == 20:
            break
    # Boards 21 through 255 repeat the level 21 route. A run that starts past level 20 goes
    # straight to the repeated boards.
    raw = FIRST_REPEATED - 1 if start_level <= FIRST_REPEATED else start_level - 1
    if start_level > FIRST_REPEATED:
        # The env is already on the start level; raw is its level byte.
        raw = env.last_state["level"]
    while raw < KILLSCREEN:
        if not apply_route(env, loaded[FIRST_REPEATED], raw, names):
            raise RuntimeError(f"route L21 did not clear board {raw + 1}")
        if raw == KILLSCREEN - 1:
            break
        if not live_at(env, raw + 1):
            raise RuntimeError(f"board {raw + 2} never started")
        settle(env)
        state = env.last_state
        if state["lives"] < lives:
            deaths += lives - state["lives"]
        lives = state["lives"]
        raw += 1
    if not live_at(env, KILLSCREEN):
        raise RuntimeError("the kill screen never started")
    values, pixels, vram = env._bridge.step(
        "noop", 0, reads=env._reads, range_read=env._range_read, pixels=False
    )
    env._begin(values, pixels, vram, {key: 0 for key in env.game.counters})
    state = env.last_state
    counts = np.frombuffer(vram, dtype=np.uint8)
    return {
        "reached": state["level"] + 1,
        "lives": state["lives"],
        "score": state["score"],
        "deaths": deaths,
        "dots": int((counts == 0x10).sum()),
        "energizers": int((counts == 0x14).sum()),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("record", help="plan a route for one level")
    rec.add_argument("--level", type=int, required=True)
    rec.add_argument("--seed", type=int, default=0)
    rec.add_argument("--out", type=Path, required=True)
    rec.add_argument("--max-steps", type=int, default=2500)
    rep = commands.add_parser("replay", help="play the routes from boot to the kill screen")
    rep.add_argument("--routes", type=Path, default=Path("data/routes"))
    rep.add_argument("--start-level", type=int, default=1)
    args = parser.parse_args()
    if args.command == "record":
        print(json.dumps(record(args.level, args.seed, args.out, args.max_steps)), flush=True)
    else:
        print(json.dumps(replay(args.routes, args.start_level)), flush=True)


if __name__ == "__main__":
    main()
