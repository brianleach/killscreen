#!/usr/bin/env python3
"""Run the Rust simulator route planner against live MAME with a simulator mirror.

The planner always chooses actions from the clean-room simulator mirror.  MAME
applies its own sticky-action draw, and the action MAME actually held is then
fed to the mirror with sticky probability zero.  Every comparable decoded state
field is checked after every step so drift is reported immediately.

Clean-room note: real boards, route folders and reports are runtime data from
the user's own MAME session.  Keep them under gitignored ``data/`` or a
temporary directory; never commit them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import validate  # noqa: E402

from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.sim_fullgame import (  # noqa: E402
    RUST_OPTION_KEYS,
    RUST_PLANNER_DEFAULTS,
    displayed_level,
    route_dir_for_level,
)
from killscreen.sim_planner_rust import RustRoutePlanner  # noqa: E402

DEFAULT_LEVELS = "1,2,5,10,15,20,21"
DEFAULT_SEEDS = "720000-720004"


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            seeds.extend(range(int(first), int(last) + 1))
        else:
            seeds.append(int(part))
    return seeds


def parse_levels(text: str) -> list[int]:
    levels: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            levels.extend(range(int(first), int(last) + 1))
        else:
            levels.append(int(part))
    return levels


def _planner_kwargs(
    *,
    paths: int | None,
    retries: int | None,
    tiles: int | None,
    steps: int | None,
    replan: int | None,
    route_candidates: int | None,
    danger_weight: float | None,
    planner_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    values = {
        "paths": paths,
        "retries": retries,
        "tiles": tiles,
        "steps": steps,
        "replan": replan,
        "route_candidates": route_candidates,
        "danger_weight": danger_weight,
    }
    kwargs: dict[str, Any] = {}
    for key, value in values.items():
        resolved = RUST_PLANNER_DEFAULTS[key] if value is None else value
        kwargs[key] = float(resolved) if key == "danger_weight" else int(resolved)
    if planner_options:
        for key in RUST_OPTION_KEYS:
            if key in planner_options and planner_options[key] is not None:
                kwargs[key] = planner_options[key]
    return kwargs


def common_state_fields(mame_state: dict[str, Any], mirror_state: dict[str, Any]) -> list[str]:
    """Return comparable scalar decoded fields shared by MAME and the mirror."""
    fields: list[str] = []
    for key in sorted(set(mame_state) & set(mirror_state)):
        if key.startswith("_"):
            continue
        left = mame_state[key]
        right = mirror_state[key]
        if isinstance(left, (int, np.integer)) and isinstance(right, (int, np.integer)):
            fields.append(key)
    return fields


def _new_field_stats(fields: list[str]) -> dict[str, dict[str, Any]]:
    return {field: {"matches": 0, "total": 0, "first_mismatch": None} for field in fields}


def _compare_state(
    step_index: int,
    mame_state: dict[str, Any],
    mirror_state: dict[str, Any],
    fields: list[str],
    field_stats: dict[str, dict[str, Any]],
) -> dict[str, dict[str, int]]:
    diffs: dict[str, dict[str, int]] = {}
    for field in fields:
        expected = int(mame_state.get(field, 0))
        actual = int(mirror_state.get(field, 0))
        stats = field_stats[field]
        stats["total"] += 1
        if expected == actual:
            stats["matches"] += 1
        else:
            if stats["first_mismatch"] is None:
                stats["first_mismatch"] = {
                    "step": step_index,
                    "mame": expected,
                    "sim": actual,
                }
            diffs[field] = {"mame": expected, "sim": actual}
    return diffs


def play_closed_loop(
    mame: Any,
    mirror: SimPacmanEnv,
    *,
    make_planner: Callable[[Path], RustRoutePlanner],
    route_dir_for: Callable[[int], Path],
    start_level: int,
    stop_level: int | None,
    max_steps: int = 5000,
    stop_on_mismatch: bool = True,
) -> dict[str, Any]:
    """Drive MAME from the mirror planner and compare every decoded state field.

    Both environments must already be started at ``start_level`` with matching
    initial state.  ``mirror`` must have sticky probability zero; the action
    MAME actually held is replayed into it each step.
    """
    started = time.perf_counter()
    initial_fields = common_state_fields(mame.last_state, mirror.last_state)
    fields = initial_fields
    field_stats = _new_field_stats(fields)
    initial_diffs = _compare_state(0, mame.last_state, mirror.last_state, fields, field_stats)
    initial_match = not initial_diffs
    first_mismatch: dict[str, Any] | None = None
    if initial_diffs:
        first_mismatch = {"step": 0, "phase": "initial", "fields": initial_diffs}
    states_compared_total = 1
    exact_states_total = int(initial_match)
    level_start_states = 0
    level_start_exact = 0
    level_mismatched_steps = 0
    level_mismatch_substates: dict[int, int] = {}
    if initial_diffs:
        level_mismatch_substates[int(mirror.last_state.get("level_substate", -1))] = 1

    current_level = int(start_level)
    current_route = route_dir_for(current_level)
    planner = make_planner(current_route)
    level_started = started
    level_start_step = 0
    level_start_deaths = 0
    deaths = 0
    previous_lives = int(mame.last_state.get("lives", 3))
    total_steps = 0
    steps_compared = 0
    exact_steps = 0
    mismatch_count = len(initial_diffs)
    mismatched_steps = 0
    stopped_on_mismatch = False
    level_records: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    terminated = truncated = False
    plans = 0
    route_hits = 0
    adaptive_plans = 0
    try:
        while total_steps < max_steps:
            if first_mismatch is not None and stop_on_mismatch and total_steps == 0:
                stopped_on_mismatch = True
                break
            action = int(planner.choose(int(mirror._last_action)))
            _obs, _reward, terminated, truncated, info = mame.step(action)
            held_action = int(mame._last_action)
            mirror.step(held_action)
            total_steps += 1
            steps_compared += 1
            states_compared_total += 1
            diffs = _compare_state(
                total_steps, mame.last_state, mirror.last_state, fields, field_stats
            )
            if diffs:
                mismatched_steps += 1
                level_mismatched_steps += 1
                mismatch_count += len(diffs)
                substate = int(mirror.last_state.get("level_substate", -1))
                level_mismatch_substates[substate] = (
                    level_mismatch_substates.get(substate, 0) + 1
                )
                if first_mismatch is None:
                    first_mismatch = {
                        "step": total_steps,
                        "phase": "step",
                        "action": action,
                        "held_action": held_action,
                        "fields": diffs,
                    }
            else:
                exact_steps += 1
                exact_states_total += 1
            lives = int(mame.last_state.get("lives", 0))
            if lives < previous_lives:
                deaths += previous_lives - lives
            previous_lives = lives
            if diffs and stop_on_mismatch:
                stopped_on_mismatch = True
                break

            nxt = displayed_level(info)
            if nxt > current_level:
                now = time.perf_counter()
                level_states = states_compared_total - level_start_states
                level_exact = exact_states_total - level_start_exact
                level_records.append(
                    {
                        "level": current_level,
                        "route_dir": str(current_route),
                        "cleared": True,
                        "lives_lost": deaths - level_start_deaths,
                        "zero_death_clear": deaths == level_start_deaths,
                        "steps": total_steps - level_start_step,
                        "seconds": round(now - level_started, 3),
                        "score": int(mame.last_state.get("score", 0)),
                        "lives_left": lives,
                        "states_compared": level_states,
                        "exact_states": level_exact,
                        "exact_state_rate": round(level_exact / level_states, 6)
                        if level_states
                        else 0.0,
                        "mismatched_steps": level_mismatched_steps,
                        "mismatch_substates": {
                            str(key): value
                            for key, value in sorted(level_mismatch_substates.items())
                        },
                    }
                )
                level_start_states = states_compared_total
                level_start_exact = exact_states_total
                level_mismatched_steps = 0
                level_mismatch_substates = {}
                next_route = route_dir_for(nxt)
                transitions.append(
                    {
                        "from_level": current_level,
                        "to_level": nxt,
                        "from_route_dir": str(current_route),
                        "to_route_dir": str(next_route),
                    }
                )
                plans += planner.plans
                route_hits += planner.route_hits
                adaptive_plans += getattr(planner, "adaptive_plans", 0)
                current_level = nxt
                current_route = next_route
                level_started = now
                level_start_step = total_steps
                level_start_deaths = deaths
                if stop_level is not None and current_level > stop_level:
                    planner = None
                    break
                planner = make_planner(current_route)

            if terminated or truncated:
                break
        if planner is not None:
            plans += planner.plans
            route_hits += planner.route_hits
            adaptive_plans += getattr(planner, "adaptive_plans", 0)
        now = time.perf_counter()
        completed = bool(level_records) and (
            stop_level is None or level_records[-1]["level"] >= stop_level
        )
        if not completed:
            level_states = states_compared_total - level_start_states
            level_exact = exact_states_total - level_start_exact
            level_records.append(
                {
                    "level": current_level,
                    "route_dir": str(current_route),
                    "cleared": False,
                    "lives_lost": deaths - level_start_deaths,
                    "zero_death_clear": False,
                    "steps": total_steps - level_start_step,
                    "seconds": round(now - level_started, 3),
                    "score": int(mame.last_state.get("score", 0)),
                    "lives_left": int(mame.last_state.get("lives", 0)),
                    "states_compared": level_states,
                    "exact_states": level_exact,
                    "exact_state_rate": round(level_exact / level_states, 6)
                    if level_states
                    else 0.0,
                    "mismatched_steps": level_mismatched_steps,
                    "mismatch_substates": {
                        str(key): value
                        for key, value in sorted(level_mismatch_substates.items())
                    },
                }
            )
        states_compared = states_compared_total
        exact_states = exact_states_total
        for stats in field_stats.values():
            stats["rate"] = stats["matches"] / stats["total"] if stats["total"] else 0.0
        return {
            "start_level": int(start_level),
            "stop_level": stop_level,
            "levels": level_records,
            "transitions": transitions,
            "steps": total_steps,
            "seconds": round(now - started, 3),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "stopped_on_mismatch": stopped_on_mismatch,
            "plans": plans,
            "route_hits": route_hits,
            "adaptive_plans": adaptive_plans,
            "compared_fields": fields,
            "initial_match": initial_match,
            "steps_compared": steps_compared,
            "exact_steps": exact_steps,
            "exact_step_rate": exact_steps / steps_compared if steps_compared else 0.0,
            "states_compared": states_compared,
            "exact_states": exact_states,
            "exact_state_rate": exact_states / states_compared if states_compared else 0.0,
            "mismatched_steps": mismatched_steps,
            "mismatch_count": mismatch_count,
            "first_mismatch": first_mismatch,
            "fields": field_stats,
        }
    finally:
        pass


def run_mame_episode(
    seed: int,
    *,
    board: str | Path | dict[str, Any],
    routes_root: str | Path,
    start_level: int,
    stop_level: int | None = None,
    l21_route_dir: str | Path | None = None,
    sticky: float = 0.25,
    start_delay_max_frames: int = 30,
    frame_skip: int = 4,
    mame_obs_mode: str = "maze",
    mirror_obs_mode: str = "maze",
    max_steps: int = 5000,
    paths: int | None = None,
    retries: int | None = None,
    tiles: int | None = None,
    steps: int | None = None,
    replan: int | None = None,
    route_candidates: int | None = None,
    danger_weight: float | None = None,
    planner_options: dict[str, Any] | None = None,
    planner_seed: int | None = None,
    random_directions: str | Path | np.ndarray | None = None,
    stop_on_mismatch: bool = True,
) -> dict[str, Any]:
    """Start MAME and a simulator mirror at ``start_level`` and run the planner."""
    from killscreen.env import KillscreenEnv
    from killscreen.pacman_start import start_at

    resolved_board = (
        json.loads(Path(board).read_text()) if isinstance(board, (str, Path)) else dict(board)
    )
    planner_kwargs = _planner_kwargs(
        paths=paths,
        retries=retries,
        tiles=tiles,
        steps=steps,
        replan=replan,
        route_candidates=route_candidates,
        danger_weight=danger_weight,
        planner_options=planner_options,
    )
    seed_for_planner = seed if planner_seed is None else int(planner_seed)
    mame = KillscreenEnv(
        "pacman",
        obs_mode=mame_obs_mode,
        frame_skip=frame_skip,
        sticky_action_prob=sticky,
        start_delay_max_frames=0,
    )
    directions = (
        np.load(random_directions)
        if isinstance(random_directions, (str, Path))
        else random_directions
    )
    mirror = SimPacmanEnv(
        resolved_board,
        level=int(start_level),
        sticky_action_prob=0.0,
        start_delay_max_frames=int(start_delay_max_frames),
        frame_skip=frame_skip,
        obs_mode=mirror_obs_mode,
        random_directions=directions,
        end_on_level_clear=False,
    )
    try:
        mame.reset(seed=seed)
        if start_delay_max_frames > 0:
            delay = int(mame.np_random.integers(0, start_delay_max_frames + 1))
        else:
            delay = 0
        start_at(mame, int(start_level), delay=delay)
        mirror.reset(seed=seed)

        def route_dir_for(level: int) -> Path:
            return route_dir_for_level(level, routes_root, l21_route_dir)

        def make_planner(route_dir: Path) -> RustRoutePlanner:
            return RustRoutePlanner(
                mirror,
                route_dir,
                resolved_board,
                seed=seed_for_planner,
                sticky=sticky,
                **planner_kwargs,
            )

        result = play_closed_loop(
            mame,
            mirror,
            make_planner=make_planner,
            route_dir_for=route_dir_for,
            start_level=int(start_level),
            stop_level=stop_level,
            max_steps=max_steps,
            stop_on_mismatch=stop_on_mismatch,
        )
    finally:
        mirror.close()
        mame.close()
    result.update(
        {
            "seed": int(seed),
            "planner": "rust",
            "delay": delay,
            "sticky": float(sticky),
            "start_delay_max_frames": int(start_delay_max_frames),
            "frame_skip": int(frame_skip),
        }
    )
    return result


def _flatten_row(row: dict[str, Any], level: int) -> dict[str, Any]:
    for record in row["levels"]:
        if int(record["level"]) == int(level):
            return {
                "level": int(level),
                "seed": int(row["seed"]),
                "delay": int(row["delay"]),
                "route_dir": record["route_dir"],
                "cleared": bool(record["cleared"]),
                "lives_lost": int(record["lives_lost"]),
                "lives_left": int(record["lives_left"]),
                "zero_death_clear": bool(record["zero_death_clear"]),
                "steps": int(record["steps"]),
                "seconds": float(record["seconds"]),
                "score": int(record["score"]),
                "steps_compared": int(row["steps_compared"]),
                "exact_steps": int(row["exact_steps"]),
                "exact_step_rate": float(row["exact_step_rate"]),
                "states_compared": int(row["states_compared"]),
                "exact_states": int(row["exact_states"]),
                "exact_state_rate": float(row["exact_state_rate"]),
                "mismatched_steps": int(row["mismatched_steps"]),
                "first_mismatch": row["first_mismatch"],
                "stopped_on_mismatch": bool(row["stopped_on_mismatch"]),
            }
    raise KeyError(level)


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    games = len(rows)
    cleared = sum(1 for row in rows if row["cleared"])
    zero = sum(1 for row in rows if row["cleared"] and row["lives_lost"] == 0)
    states_compared = sum(int(row["states_compared"]) for row in rows)
    exact_states = sum(int(row["exact_states"]) for row in rows)
    return {
        "games": games,
        "cleared": cleared,
        "clear_rate": round(cleared / games, 4) if games else 0.0,
        "mean_lives_lost": round(sum(row["lives_lost"] for row in rows) / games, 3)
        if games
        else 0.0,
        "zero_death_clears": zero,
        "mean_steps": round(sum(row["steps"] for row in rows) / games, 2) if games else 0.0,
        "mean_seconds": round(sum(row["seconds"] for row in rows) / games, 3) if games else 0.0,
        "total_seconds": round(sum(row["seconds"] for row in rows), 3),
        "states_compared": states_compared,
        "exact_states": exact_states,
        "exact_state_rate": round(exact_states / states_compared, 6) if states_compared else 0.0,
        "mismatched_games": sum(1 for row in rows if row["mismatched_steps"]),
        "first_mismatch": next(
            (row["first_mismatch"] for row in rows if row["first_mismatch"] is not None),
            None,
        ),
    }


def _level_task(task: dict[str, Any]) -> dict[str, Any]:
    payload = dict(task)
    level = int(payload.pop("level"))
    episode = run_mame_episode(**payload, start_level=level, stop_level=level)
    row = _flatten_row(episode, level)
    row["plans"] = int(episode["plans"])
    row["route_hits"] = int(episode["route_hits"])
    row["adaptive_plans"] = int(episode["adaptive_plans"])
    return row


def evaluate_mame_levels(
    levels: list[int],
    seeds: list[int],
    *,
    workers: int = 1,
    progress: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    tasks: list[dict[str, Any]] = []
    for level in levels:
        for seed in seeds:
            tasks.append(
                {
                    "seed": int(seed),
                    "level": int(level),
                    **kwargs,
                }
            )
    began = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            row = _level_task(task)
            rows.append(row)
            if progress:
                print(json.dumps(row), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=get_context("spawn")) as pool:
            for row in pool.map(_level_task, tasks):
                rows.append(row)
                if progress:
                    print(json.dumps(row), flush=True)
    seconds = time.perf_counter() - began
    by_level = {
        int(level): summarize_rows([row for row in rows if row["level"] == int(level)])
        for level in levels
    }
    return {
        "planner": "rust",
        "levels": by_level,
        "results": rows,
        "seconds": round(seconds, 3),
        "workers": int(workers),
    }


def _add_planner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--board", type=Path, required=True)
    parser.add_argument("--routes-root", type=Path, required=True)
    parser.add_argument("--l21-route-dir", type=Path, default=None)
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--mame-obs-mode", default="maze")
    parser.add_argument("--mirror-obs-mode", default="maze")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--paths", type=int, default=None)
    parser.add_argument("--retries", type=int, default=None)
    parser.add_argument("--tiles", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--replan", type=int, default=None)
    parser.add_argument("--route-candidates", type=int, default=None)
    parser.add_argument("--danger-weight", type=float, default=None)
    parser.add_argument("--planner-seed", type=int, default=None)
    parser.add_argument("--random-directions", type=Path, default=None)
    parser.add_argument("--continue-on-mismatch", action="store_true")
    for key in RUST_OPTION_KEYS:
        flag = "--" + key.replace("_", "-")
        if key in (
            "common_random",
            "keep_previous",
            "route_actions",
            "adaptive",
            "recover_path",
            "recover_greedy",
            "expectimax",
        ):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        elif key in (
            "trials",
            "action_frames",
            "adaptive_trials",
            "adversarial_stickies",
            "adversarial_double_stickies",
            "adversarial_triple_stickies",
            "threads",
            "adaptive_steps",
            "endgame_dots",
            "expectimax_horizon",
            "expectimax_beam",
            "expectimax_threads",
            "path_lookahead",
            "near_route_candidates",
            "route_dots_diff",
            "route_max_tile_distance",
        ):
            parser.add_argument(flag, type=int, default=None)
        else:
            parser.add_argument(flag, type=float, default=None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _add_planner_args(parser)
    parser.add_argument("--levels", default=DEFAULT_LEVELS)
    parser.add_argument("--seeds", default=DEFAULT_SEEDS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--chain-start-level", type=int, default=None)
    parser.add_argument("--chain-stop-level", type=int, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    planner_options = {
        key: getattr(args, key) for key in RUST_OPTION_KEYS if getattr(args, key) is not None
    }
    common = {
        "board": args.board,
        "routes_root": args.routes_root,
        "l21_route_dir": args.l21_route_dir,
        "sticky": args.sticky,
        "start_delay_max_frames": args.start_delay_max_frames,
        "frame_skip": args.frame_skip,
        "mame_obs_mode": args.mame_obs_mode,
        "mirror_obs_mode": args.mirror_obs_mode,
        "max_steps": args.max_steps,
        "paths": args.paths,
        "retries": args.retries,
        "tiles": args.tiles,
        "steps": args.steps,
        "replan": args.replan,
        "route_candidates": args.route_candidates,
        "danger_weight": args.danger_weight,
        "planner_options": planner_options or None,
        "planner_seed": args.planner_seed,
        "random_directions": args.random_directions,
        "stop_on_mismatch": not args.continue_on_mismatch,
    }
    if args.chain_start_level is not None:
        seeds = parse_seeds(args.seeds)
        rows = [
            run_mame_episode(
                seed,
                start_level=args.chain_start_level,
                stop_level=args.chain_stop_level,
                **common,
            )
            for seed in seeds
        ]
        summary: dict[str, Any] = {
            "mode": "chain",
            "planner": "rust",
            "start_level": args.chain_start_level,
            "stop_level": args.chain_stop_level,
            "seeds": seeds,
            "results": rows,
        }
        print(json.dumps(summary, indent=2), flush=True)
    else:
        levels = parse_levels(args.levels)
        seeds = parse_seeds(args.seeds)
        summary = evaluate_mame_levels(
            levels,
            seeds,
            workers=args.workers,
            progress=args.progress,
            **common,
        )
        print(json.dumps(summary["levels"], indent=2), flush=True)
    if args.json_out is not None:
        validate._safe_output_path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
