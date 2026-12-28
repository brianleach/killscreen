#!/usr/bin/env python3
"""Evaluate a Pac-Man checkpoint on live MAME at chosen starting levels.

This mirrors ``scripts/eval_sim_levels.py`` for MAME and keeps per-seed
clears, steps and lives lost in one JSON report.  Clean-room note: run against
the user's own ROMs; reports stay under gitignored ``data/`` or a temp dir.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import validate  # noqa: E402


def parse_seeds(spec: str) -> list[int]:
    seeds: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            seeds.extend(range(int(first), int(last) + 1))
        else:
            seeds.append(int(part))
    return seeds


def parse_levels(spec: str) -> list[int]:
    levels: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            levels.extend(range(int(first), int(last) + 1))
        else:
            levels.append(int(part))
    return levels


def run_one(
    seed: int,
    level: int,
    policy: str,
    sticky: float,
    delay_max: int,
    max_steps: int,
) -> dict[str, Any]:
    import torch

    from killscreen.env import KillscreenEnv
    from killscreen.eval import checkpoint_policy, env_settings, run_episode
    from killscreen.pacman_start import PacmanStart
    from killscreen.ppo import load_checkpoint

    torch.set_num_threads(1)
    model, meta = load_checkpoint(policy, device="cpu")
    settings = env_settings(meta)
    settings.pop("start_level", None)
    env = KillscreenEnv(
        "pacman",
        sticky_action_prob=sticky,
        start_delay_max_frames=0,
        **settings,
    )
    env = PacmanStart(env, level, delay_max_frames=delay_max)
    try:
        episode = run_episode(
            env,
            checkpoint_policy(model, device="cpu"),
            seed,
            max_steps=max_steps,
            stop_after_level=level,
        )
    finally:
        env.close()
    return {
        "seed": int(seed),
        "level": int(level),
        "cleared": bool(episode["highest_level"] > level),
        "steps": int(episode["steps"]),
        "lives_lost": int(episode["lives_lost_total"]),
        "score": int(episode["score"]),
        "highest_level": int(episode["highest_level"]),
    }


def _task(task: dict[str, Any]) -> dict[str, Any]:
    return run_one(**task)


def evaluate(
    policy: str,
    levels: list[int],
    seeds: list[int],
    *,
    sticky: float = 0.25,
    delay_max: int = 30,
    max_steps: int = 30000,
    workers: int = 5,
    progress: bool = False,
) -> dict[str, Any]:
    tasks = [
        {
            "seed": seed,
            "level": level,
            "policy": policy,
            "sticky": sticky,
            "delay_max": delay_max,
            "max_steps": max_steps,
        }
        for level in levels
        for seed in seeds
    ]
    began = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            row = _task(task)
            rows.append(row)
            if progress:
                print(json.dumps(row), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for row in pool.map(_task, tasks):
                rows.append(row)
                if progress:
                    print(json.dumps(row), flush=True)
    by_level: dict[int, dict[str, Any]] = {}
    for level in levels:
        selected = [row for row in rows if row["level"] == level]
        games = len(selected)
        cleared = sum(row["cleared"] for row in selected)
        by_level[level] = {
            "games": games,
            "cleared": cleared,
            "clear_rate": round(cleared / games, 4) if games else 0.0,
            "mean_lives_lost": round(
                sum(row["lives_lost"] for row in selected) / games, 3
            )
            if games
            else 0.0,
            "mean_steps": round(sum(row["steps"] for row in selected) / games, 2)
            if games
            else 0.0,
        }
    return {
        "policy": policy,
        "sticky": sticky,
        "delay_max": delay_max,
        "levels": by_level,
        "results": rows,
        "seconds": round(time.perf_counter() - began, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--levels", default="1,2,5,10,15,20")
    parser.add_argument("--seeds", default="700000-700004")
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--delay-max-frames", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--progress", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = evaluate(
        args.policy,
        parse_levels(args.levels),
        parse_seeds(args.seeds),
        sticky=args.sticky,
        delay_max=args.delay_max_frames,
        max_steps=args.max_steps,
        workers=args.workers,
        progress=args.progress,
    )
    print(json.dumps(summary["levels"], indent=2), flush=True)
    if args.out is not None:
        validate._safe_output_path(args.out).write_text(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
