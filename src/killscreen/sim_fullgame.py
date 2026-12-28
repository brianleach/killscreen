"""Multi-level simulator planner harness.

Runs ``SimRoutePlanner`` (Python) or ``RustRoutePlanner`` (Rust rollouts) over
``SimPacmanEnv`` starting at any displayed level, switching route folders per
level (``sim_routes/L{level}`` for levels 1-20 and the recorded level-21 route
folder for level 21 and above).  Real boards and route data are runtime inputs
under gitignored ``data/``; nothing here commits real maze data.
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
PLANNERS = ("python", "rust")
PYTHON_PLANNER_DEFAULTS: dict[str, Any] = {
    "paths": 24,
    "retries": 4,
    "tiles": 48,
    "steps": 64,
    "replan": 1,
    "route_candidates": 3,
    "danger_weight": 0.0,
}
RUST_PLANNER_DEFAULTS: dict[str, Any] = {
    "paths": 24,
    "retries": 4,
    "tiles": 72,
    "steps": 96,
    "replan": 1,
    "route_candidates": 3,
    "danger_weight": 0.0,
}
RUST_OPTION_KEYS = (
    "trials",
    "death_penalty",
    "death_step_bonus",
    "risk_weight",
    "ghost_weight",
    "danger_radius",
    "step_danger_weight",
    "rollout_sticky",
    "common_random",
    "keep_previous",
    "route_bonus",
    "route_actions",
    "clear_bonus",
    "dot_weight",
    "dot_decay_steps",
    "progress_weight",
    "progress_cap",
    "action_frames",
    "adaptive",
    "danger_threshold",
    "adaptive_trials",
    "recover_path",
    "adversarial_stickies",
    "recover_ghost_weight",
    "recover_greedy",
    "adversarial_double_stickies",
    "adversarial_triple_stickies",
    "max_dots_diff",
    "adaptive_paths",
    "adaptive_on_death",
    "threads",
    "death_rate_weight",
    "adaptive_death_threshold",
    "adaptive_steps",
    "endgame_dots",
    "expectimax",
    "expectimax_horizon",
    "expectimax_beam",
    "expectimax_risk",
    "expectimax_death_penalty",
    "expectimax_clear_bonus",
    "expectimax_dot_reward",
    "expectimax_progress_weight",
    "expectimax_danger_weight",
    "expectimax_threads",
    "expectimax_survival_reward",
    "path_lookahead",
    "death_tolerance",
    "near_route_candidates",
    "route_dots_diff",
    "route_max_tile_distance",
)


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


def _normalize_planner(planner: str) -> str:
    name = str(planner).lower()
    if name not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}; expected one of {PLANNERS}")
    return name


def _resolve_obs_mode(planner: str, obs_mode: str | None) -> str:
    if obs_mode is not None:
        return obs_mode
    return "maze_turns" if _normalize_planner(planner) == "rust" else "maze"


def _planner_kwargs(
    planner: str,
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
    name = _normalize_planner(planner)
    defaults = RUST_PLANNER_DEFAULTS if name == "rust" else PYTHON_PLANNER_DEFAULTS
    values = {
        "paths": paths,
        "retries": retries,
        "tiles": tiles,
        "steps": steps,
        "replan": replan,
        "route_candidates": route_candidates,
        "danger_weight": danger_weight,
    }
    kwargs = {
        key: int(value if value is not None else defaults[key])
        if key not in ("danger_weight",)
        else float(value if value is not None else defaults[key])
        for key, value in values.items()
    }
    if planner_options:
        if name != "rust":
            raise ValueError("planner_options are only supported by the rust planner")
        for key in RUST_OPTION_KEYS:
            if key in planner_options and planner_options[key] is not None:
                kwargs[key] = planner_options[key]
    return kwargs


def _make_planner(
    planner: str,
    planner_factory: Callable[..., Any] | None,
    env: SimPacmanEnv,
    route_dir: str | Path,
    board: str | Path | dict[str, Any],
    *,
    seed: int,
    sticky: float,
    kwargs: dict[str, Any],
) -> Any:
    name = _normalize_planner(planner)
    if planner_factory is not None:
        return planner_factory(env, route_dir, board, seed=seed, sticky=sticky, **kwargs)
    if name == "rust":
        from killscreen.sim_planner_rust import RustRoutePlanner

        return RustRoutePlanner(env, route_dir, board, seed=seed, sticky=sticky, **kwargs)
    return SimRoutePlanner(env, route_dir, board, seed=seed, sticky=sticky, **kwargs)


def evaluate_level_seed(
    seed: int,
    *,
    board: str | Path | dict[str, Any],
    route_dir: str | Path,
    level: int,
    sticky: float = 0.25,
    start_delay_max_frames: int = 30,
    frame_skip: int = 4,
    obs_mode: str | None = None,
    max_steps: int = 5000,
    planner: str = "python",
    paths: int | None = None,
    retries: int | None = None,
    tiles: int | None = None,
    steps: int | None = None,
    replan: int | None = None,
    route_candidates: int | None = None,
    danger_weight: float | None = None,
    planner_options: dict[str, Any] | None = None,
    planner_seed: int | None = None,
    random_directions: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Play one displayed level from a fresh start and stop when it is cleared."""
    planner_name = _normalize_planner(planner)
    env = SimPacmanEnv(
        board,
        level=int(level),
        sticky_action_prob=sticky,
        start_delay_max_frames=start_delay_max_frames,
        frame_skip=frame_skip,
        obs_mode=_resolve_obs_mode(planner_name, obs_mode),
        end_on_level_clear=True,
        random_directions=random_directions,
    )
    obs, info = env.reset(seed=seed)
    del obs
    start_displayed = displayed_level(info)
    start_lives = int(info.get("lives", 3))
    planner = _make_planner(
        planner_name,
        None,
        env,
        route_dir,
        board,
        seed=seed if planner_seed is None else planner_seed,
        sticky=sticky,
        kwargs=_planner_kwargs(
            planner_name,
            paths=paths,
            retries=retries,
            tiles=tiles,
            steps=steps,
            replan=replan,
            route_candidates=route_candidates,
            danger_weight=danger_weight,
            planner_options=planner_options,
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
            "planner": planner_name,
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
    obs_mode: str | None = None,
    max_steps: int = 5000,
    planner: str = "python",
    paths: int | None = None,
    retries: int | None = None,
    tiles: int | None = None,
    steps: int | None = None,
    replan: int | None = None,
    route_candidates: int | None = None,
    danger_weight: float | None = None,
    planner_options: dict[str, Any] | None = None,
    planner_seed: int | None = None,
    random_directions: np.ndarray | list[int] | None = None,
    planner_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Play from ``start_level`` and switch route_dir as displayed levels advance.

    A level counts as cleared when ``level_display`` increases.  If
    ``stop_level`` is given, the run stops after that displayed level clears.
    """
    planner_name = _normalize_planner(planner)
    env = SimPacmanEnv(
        board,
        level=int(start_level),
        sticky_action_prob=sticky,
        start_delay_max_frames=start_delay_max_frames,
        frame_skip=frame_skip,
        obs_mode=_resolve_obs_mode(planner_name, obs_mode),
        end_on_level_clear=False,
        random_directions=random_directions,
    )
    obs, info = env.reset(seed=seed)
    del obs
    current = displayed_level(info)
    current_route = route_dir_for_level(current, routes_root, l21_route_dir)
    resolved_kwargs = _planner_kwargs(
        planner_name,
        paths=paths,
        retries=retries,
        tiles=tiles,
        steps=steps,
        replan=replan,
        route_candidates=route_candidates,
        danger_weight=danger_weight,
        planner_options=planner_options,
    )
    planner = _make_planner(
        planner_name,
        planner_factory,
        env,
        current_route,
        board,
        seed=seed if planner_seed is None else planner_seed,
        sticky=sticky,
        kwargs=resolved_kwargs,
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
                planner = _make_planner(
                    planner_name,
                    planner_factory,
                    env,
                    current_route,
                    board,
                    seed=seed if planner_seed is None else planner_seed,
                    sticky=sticky,
                    kwargs=resolved_kwargs,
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
            "planner": planner_name,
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
        "planner": kwargs.get("planner", "python"),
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
    parser.add_argument("--obs-mode", default=None)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--planner", choices=PLANNERS, default="python")
    parser.add_argument("--paths", type=int, default=None)
    parser.add_argument("--retries", type=int, default=None)
    parser.add_argument("--tiles", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--replan", type=int, default=None)
    parser.add_argument("--route-candidates", type=int, default=None)
    parser.add_argument("--danger-weight", type=float, default=None)
    parser.add_argument("--danger-radius", type=float, default=None)
    parser.add_argument("--step-danger-weight", type=float, default=None)
    parser.add_argument("--planner-seed", type=int, default=None)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--death-penalty", type=float, default=None)
    parser.add_argument("--death-step-bonus", type=float, default=None)
    parser.add_argument("--risk-weight", type=float, default=None)
    parser.add_argument("--ghost-weight", type=float, default=None)
    parser.add_argument("--rollout-sticky", type=float, default=None)
    parser.add_argument("--common-random", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--keep-previous", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--route-bonus", type=float, default=None)
    parser.add_argument("--route-actions", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--clear-bonus", type=float, default=None)
    parser.add_argument("--dot-weight", type=float, default=None)
    parser.add_argument("--dot-decay-steps", type=float, default=None)
    parser.add_argument("--progress-weight", type=float, default=None)
    parser.add_argument("--progress-cap", type=float, default=None)
    parser.add_argument("--action-frames", type=int, default=None)
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--danger-threshold", type=float, default=None)
    parser.add_argument("--adaptive-trials", type=int, default=None)
    parser.add_argument("--recover-path", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--adversarial-stickies", type=int, default=None)
    parser.add_argument("--recover-ghost-weight", type=float, default=None)
    parser.add_argument("--recover-greedy", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--adversarial-double-stickies", type=int, default=None)
    parser.add_argument("--adversarial-triple-stickies", type=int, default=None)
    parser.add_argument("--max-dots-diff", type=int, default=None)
    parser.add_argument("--adaptive-paths", type=int, default=None)
    parser.add_argument("--adaptive-on-death", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--death-rate-weight", type=float, default=None)
    parser.add_argument("--adaptive-death-threshold", type=float, default=None)
    parser.add_argument("--adaptive-steps", type=int, default=None)
    parser.add_argument("--endgame-dots", type=int, default=None)
    parser.add_argument("--expectimax", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--expectimax-horizon", type=int, default=None)
    parser.add_argument("--expectimax-beam", type=int, default=None)
    parser.add_argument("--expectimax-risk", type=float, default=None)
    parser.add_argument("--expectimax-death-penalty", type=float, default=None)
    parser.add_argument("--expectimax-clear-bonus", type=float, default=None)
    parser.add_argument("--expectimax-dot-reward", type=float, default=None)
    parser.add_argument("--expectimax-progress-weight", type=float, default=None)
    parser.add_argument("--expectimax-danger-weight", type=float, default=None)
    parser.add_argument("--expectimax-threads", type=int, default=None)
    parser.add_argument("--expectimax-survival-reward", type=float, default=None)
    parser.add_argument("--path-lookahead", type=int, default=None)
    parser.add_argument("--death-tolerance", type=float, default=None)
    parser.add_argument("--near-route-candidates", type=int, default=None)
    parser.add_argument("--route-dots-diff", type=int, default=None)
    parser.add_argument("--route-max-tile-distance", type=int, default=None)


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
    planner_options = {
        key: getattr(args, key) for key in RUST_OPTION_KEYS if getattr(args, key) is not None
    }
    planner_kwargs = {
        "board": args.board,
        "routes_root": args.routes_root,
        "l21_route_dir": args.l21_route_dir,
        "sticky": args.sticky,
        "start_delay_max_frames": args.start_delay_max_frames,
        "frame_skip": args.frame_skip,
        "obs_mode": args.obs_mode,
        "max_steps": args.max_steps,
        "planner": args.planner,
        "paths": args.paths,
        "retries": args.retries,
        "tiles": args.tiles,
        "steps": args.steps,
        "replan": args.replan,
        "route_candidates": args.route_candidates,
        "danger_weight": args.danger_weight,
        "planner_options": planner_options or None,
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
            "planner": args.planner,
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
