"""Multi-level simulator planner harness.

Runs ``SimRoutePlanner`` over ``SimPacmanEnv`` starting at any displayed level,
switching route folders per level (``sim_routes/L{level}`` for levels 1-20 and
the recorded level-21 route folder for level 21 and above).  Real boards and
route data are runtime inputs under gitignored ``data/``; nothing here commits
real maze data.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from killscreen.sim_env import SimPacmanEnv
from killscreen.sim_planner import SimRoutePlanner

DEFAULT_LEVELS = "1,2,5,10,15,20,21"
DEFAULT_SEEDS = "10000-10004"


def displayed_level(info: dict[str, Any]) -> int:
    if "level_display" in info and info["level_display"] is not None:
        return int(info["level_display"])
    return int(info["level"]) + 1


def route_dir_for_level(
    level: int,
    routes_root: str | Path,
    l21_route_dir: str | Path | None = None,
) -> Path:
    """Return the route folder for a displayed level."""
    level = int(level)
    root = Path(routes_root)
    if 1 <= level <= 20:
        return root / f"L{level}"
    if l21_route_dir is not None:
        return Path(l21_route_dir)
    return root.parent / "routes_frames_plus" / "L21"


def _parse_seeds(text: str) -> list[int]:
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


def _parse_levels(text: str) -> list[int]:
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
    paths: int,
    retries: int,
    tiles: int,
    steps: int,
    replan: int,
    route_candidates: int,
    danger_weight: float,
) -> dict[str, Any]:
    return {
        "paths": int(paths),
        "retries": int(retries),
        "tiles": int(tiles),
        "steps": int(steps),
        "replan": int(replan),
        "route_candidates": int(route_candidates),
        "danger_weight": float(danger_weight),
    }


def evaluate_level_seed(
    seed: int,
    *,
    board: str | Path | dict[str, Any],
    route_dir: str | Path,
    level: int,
    sticky: float = 0.25,
    start_delay_max_frames: int = 30,
    frame_skip: int = 4,
    obs_mode: str = "maze",
    max_steps: int = 5000,
    paths: int = 24,
    retries: int = 4,
    tiles: int = 48,
    steps: int = 64,
    replan: int = 1,
    route_candidates: int = 3,
    danger_weight: float = 0.0,
    planner_seed: int | None = None,
    random_directions: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Play one displayed level from a fresh start and stop when it is cleared."""
    env = SimPacmanEnv(
        board,
        level=int(level),
        sticky_action_prob=sticky,
        start_delay_max_frames=start_delay_max_frames,
        frame_skip=frame_skip,
        obs_mode=obs_mode,
        end_on_level_clear=True,
        random_directions=random_directions,
    )
    obs, info = env.reset(seed=seed)
    del obs
    start_displayed = displayed_level(info)
    start_lives = int(info.get("lives", 3))
    planner = SimRoutePlanner(
        env,
        route_dir,
        board,
        seed=seed if planner_seed is None else planner_seed,
        sticky=sticky,
        **_planner_kwargs(
            paths=paths,
            retries=retries,
            tiles=tiles,
            steps=steps,
            replan=replan,
            route_candidates=route_candidates,
            danger_weight=danger_weight,
        ),
    )
    began = time.perf_counter()
    steps_played = 0
    cleared = False
    terminated = truncated = False
    try:
        while steps_played < max_steps:
            action = planner.choose(int(env._last_action))
            obs, _reward, terminated, truncated, info = env.step(action)
            del obs
            steps_played += 1
            if displayed_level(info) > start_displayed:
                cleared = True
                break
            if terminated or truncated:
                break
        seconds = time.perf_counter() - began
        lives_left = int(info.get("lives", 0))
        lives_lost = max(0, start_lives - lives_left)
        return {
            "level": int(level),
            "seed": int(seed),
            "route_dir": str(route_dir),
            "cleared": bool(cleared),
            "lives_left": lives_left,
            "lives_lost": lives_lost,
            "zero_death_clear": bool(cleared and lives_lost == 0),
            "steps": steps_played,
            "seconds": round(seconds, 3),
            "seconds_per_step": round(seconds / max(1, steps_played), 5),
            "plans": planner.plans,
            "route_hits": planner.route_hits,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
    finally:
        env.close()


def run_multilevel_episode(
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
    obs_mode: str = "maze",
    max_steps: int = 5000,
    paths: int = 24,
    retries: int = 4,
    tiles: int = 48,
    steps: int = 64,
    replan: int = 1,
    route_candidates: int = 3,
    danger_weight: float = 0.0,
    planner_seed: int | None = None,
    random_directions: np.ndarray | list[int] | None = None,
    planner_factory: Callable[..., SimRoutePlanner] | None = None,
) -> dict[str, Any]:
    """Play from ``start_level`` and switch route_dir as displayed levels advance.

    A level counts as cleared when ``level_display`` increases.  If
    ``stop_level`` is given, the run stops after that displayed level clears.
    """
    env = SimPacmanEnv(
        board,
        level=int(start_level),
        sticky_action_prob=sticky,
        start_delay_max_frames=start_delay_max_frames,
        frame_skip=frame_skip,
        obs_mode=obs_mode,
        end_on_level_clear=False,
        random_directions=random_directions,
    )
    obs, info = env.reset(seed=seed)
    del obs
    current = displayed_level(info)
    current_route = route_dir_for_level(current, routes_root, l21_route_dir)
    make_planner = planner_factory or SimRoutePlanner
    planner = make_planner(
        env,
        current_route,
        board,
        seed=seed if planner_seed is None else planner_seed,
        sticky=sticky,
        **_planner_kwargs(
            paths=paths,
            retries=retries,
            tiles=tiles,
            steps=steps,
            replan=replan,
            route_candidates=route_candidates,
            danger_weight=danger_weight,
        ),
    )
    started = time.perf_counter()
    level_started = started
    level_start_step = 0
    level_start_lives = int(info.get("lives", 3))
    deaths = 0
    level_start_deaths = 0
    previous_lives = level_start_lives
    total_steps = 0
    level_records: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    terminated = truncated = False
    try:
        while total_steps < max_steps:
            action = planner.choose(int(env._last_action))
            obs, _reward, terminated, truncated, info = env.step(action)
            del obs
            total_steps += 1
            lives = int(info.get("lives", 0))
            if lives < previous_lives:
                deaths += previous_lives - lives
            previous_lives = lives
            nxt = displayed_level(info)
            if nxt > current:
                now = time.perf_counter()
                level_records.append(
                    {
                        "level": current,
                        "route_dir": str(current_route),
                        "cleared": True,
                        "lives_lost": deaths - level_start_deaths,
                        "zero_death_clear": deaths == level_start_deaths,
                        "steps": total_steps - level_start_step,
                        "seconds": round(now - level_started, 3),
                    }
                )
                next_route = route_dir_for_level(nxt, routes_root, l21_route_dir)
                transitions.append(
                    {
                        "from_level": current,
                        "to_level": nxt,
                        "from_route_dir": str(current_route),
                        "to_route_dir": str(next_route),
                    }
                )
                current = nxt
                current_route = next_route
                level_started = now
                level_start_step = total_steps
                level_start_lives = lives
                level_start_deaths = deaths
                if stop_level is not None and current > stop_level:
                    break
                planner = make_planner(
                    env,
                    current_route,
                    board,
                    seed=seed if planner_seed is None else planner_seed,
                    sticky=sticky,
                    **_planner_kwargs(
                        paths=paths,
                        retries=retries,
                        tiles=tiles,
                        steps=steps,
                        replan=replan,
                        route_candidates=route_candidates,
                        danger_weight=danger_weight,
                    ),
                )
            if terminated or truncated:
                break
        now = time.perf_counter()
        completed = bool(level_records) and (
            stop_level is None or level_records[-1]["level"] >= stop_level
        )
        if not completed:
            level_records.append(
                {
                    "level": current,
                    "route_dir": str(current_route),
                    "cleared": False,
                    "lives_lost": deaths - level_start_deaths,
                    "zero_death_clear": False,
                    "steps": total_steps - level_start_step,
                    "seconds": round(now - level_started, 3),
                }
            )
        return {
            "seed": int(seed),
            "start_level": int(start_level),
            "stop_level": stop_level,
            "levels": level_records,
            "transitions": transitions,
            "steps": total_steps,
            "seconds": round(now - started, 3),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
    finally:
        env.close()


def summarize_level(rows: list[dict[str, Any]]) -> dict[str, Any]:
    games = len(rows)
    cleared = sum(1 for row in rows if row["cleared"])
    zero = sum(1 for row in rows if row["cleared"] and row["lives_lost"] == 0)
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
        "mean_plans": round(sum(row.get("plans", 0) for row in rows) / games, 2) if games else 0.0,
        "mean_route_hits": round(sum(row.get("route_hits", 0) for row in rows) / games, 2)
        if games
        else 0.0,
    }


def _level_task(task: dict[str, Any]) -> dict[str, Any]:
    return evaluate_level_seed(**task)


def evaluate_levels(
    levels: list[int],
    seeds: list[int],
    *,
    board: str | Path | dict[str, Any],
    routes_root: str | Path,
    l21_route_dir: str | Path | None = None,
    workers: int = 1,
    progress: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Evaluate each displayed level independently over the same seeds."""
    tasks: list[dict[str, Any]] = []
    for level in levels:
        route_dir = route_dir_for_level(level, routes_root, l21_route_dir)
        for seed in seeds:
            tasks.append(
                {
                    "seed": int(seed),
                    "board": board,
                    "route_dir": str(route_dir),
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
        int(level): summarize_level([row for row in rows if row["level"] == int(level)])
        for level in levels
    }
    return {
        "levels": by_level,
        "results": rows,
        "seconds": round(seconds, 3),
        "workers": int(workers),
    }


def _load_random_directions(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray(np.load(path)).reshape(-1)


def _add_planner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--board", type=Path, required=True)
    parser.add_argument("--routes-root", type=Path, required=True)
    parser.add_argument("--l21-route-dir", type=Path, default=None)
    parser.add_argument("--random-directions", type=Path, default=None)
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--frame-skip", type=int, default=4)
    parser.add_argument("--obs-mode", default="maze")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--paths", type=int, default=24)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--tiles", type=int, default=48)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--replan", type=int, default=1)
    parser.add_argument("--route-candidates", type=int, default=3)
    parser.add_argument("--danger-weight", type=float, default=0.0)
    parser.add_argument("--planner-seed", type=int, default=None)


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

    random_directions = _load_random_directions(args.random_directions)
    planner_kwargs = {
        "board": args.board,
        "routes_root": args.routes_root,
        "l21_route_dir": args.l21_route_dir,
        "sticky": args.sticky,
        "start_delay_max_frames": args.start_delay_max_frames,
        "frame_skip": args.frame_skip,
        "obs_mode": args.obs_mode,
        "max_steps": args.max_steps,
        "paths": args.paths,
        "retries": args.retries,
        "tiles": args.tiles,
        "steps": args.steps,
        "replan": args.replan,
        "route_candidates": args.route_candidates,
        "danger_weight": args.danger_weight,
        "planner_seed": args.planner_seed,
        "random_directions": random_directions,
    }
    if args.chain_start_level is not None:
        seeds = _parse_seeds(args.seeds)
        rows = [
            run_multilevel_episode(
                seed,
                start_level=args.chain_start_level,
                stop_level=args.chain_stop_level,
                **planner_kwargs,
            )
            for seed in seeds
        ]
        summary = {
            "mode": "chain",
            "start_level": args.chain_start_level,
            "stop_level": args.chain_stop_level,
            "seeds": seeds,
            "results": rows,
        }
        print(json.dumps(summary, indent=2), flush=True)
    else:
        levels = _parse_levels(args.levels)
        seeds = _parse_seeds(args.seeds)
        summary = evaluate_levels(
            levels,
            seeds,
            workers=args.workers,
            progress=args.progress,
            **planner_kwargs,
        )
        print(json.dumps(summary["levels"], indent=2), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
