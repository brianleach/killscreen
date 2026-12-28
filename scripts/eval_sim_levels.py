"""Evaluate a checkpoint on one or more displayed levels in the simulator.

Runs greedy games at sticky 0.25 and start delay 30 by default and reports
clear rate and lives lost per level.  Board path is a runtime argument; output
stays under gitignored runs/ or data/.

Example:
  python scripts/eval_sim_levels.py --policy checkpoints/pac21_sticky_best.pt \
      --board data/sim/board_l21.json --levels 1,2,5,10,15,20 \
      --seeds 700000-700019 --workers 6 \
      --random-directions /path/to/runtime_rng_cand.npy
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np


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


def load_random_directions(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray(np.load(path)).reshape(-1)


def run_one(
    seed: int,
    level: int,
    policy: str,
    board: str,
    sticky: float,
    delay: int,
    max_steps: int,
    random_directions: np.ndarray | list[int] | None = None,
) -> dict:
    import torch

    from killscreen.ppo import greedy_action, load_checkpoint
    from killscreen.sim_env import SimPacmanEnv

    torch.set_num_threads(1)
    model, meta = load_checkpoint(policy)
    if meta["obs_mode"] != "maze_turns":
        raise ValueError(f"{policy} plays from {meta['obs_mode']}, not maze_turns")
    env = SimPacmanEnv(
        board,
        level=level,
        sticky_action_prob=sticky,
        start_delay_max_frames=delay,
        obs_mode="maze_turns",
        random_directions=random_directions,
    )
    obs, info = env.reset(seed=seed)
    steps = 0
    lives = int(info.get("lives", 3))
    lives_lost = 0
    cleared = 0
    while steps < max_steps:
        obs, _, term, trunc, info = env.step(int(greedy_action(model, obs)))
        steps += 1
        new_lives = int(info.get("lives", lives))
        if new_lives < lives:
            lives_lost += lives - new_lives
        lives = new_lives
        if int(info["level_display"]) > level:
            cleared = 1
            break
        if term or trunc:
            break
    env.close()
    return {
        "seed": seed,
        "level": level,
        "cleared": cleared,
        "steps": steps,
        "lives": lives,
        "lives_lost": lives_lost,
    }


def evaluate(
    policy: str,
    board: str,
    levels: list[int],
    seeds: list[int],
    *,
    sticky: float = 0.25,
    delay: int = 30,
    max_steps: int = 30000,
    workers: int = 6,
    random_directions: np.ndarray | list[int] | None = None,
) -> dict:
    tasks = [(seed, level) for level in levels for seed in seeds]
    rows = []
    if workers <= 1:
        for seed, level in tasks:
            rows.append(
                run_one(seed, level, policy, board, sticky, delay, max_steps, random_directions)
            )
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            jobs = [
                pool.submit(
                    run_one,
                    seed,
                    level,
                    policy,
                    board,
                    sticky,
                    delay,
                    max_steps,
                    random_directions,
                )
                for seed, level in tasks
            ]
            for done in as_completed(jobs):
                rows.append(done.result())
    by_level = {}
    for level in levels:
        selected = [row for row in rows if row["level"] == level]
        cleared = sum(row["cleared"] for row in selected)
        by_level[str(level)] = {
            "games": len(selected),
            "cleared": cleared,
            "clear_rate": cleared / max(1, len(selected)),
            "mean_lives_lost": float(
                np.mean([row.get("lives_lost", 3 - row["lives"]) for row in selected])
            )
            if selected
            else 0.0,
            "mean_steps": float(np.mean([row["steps"] for row in selected])) if selected else 0.0,
        }
    return {"policy": policy, "levels": by_level, "episodes": rows}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--board", default="data/sim/board_l21.json")
    parser.add_argument("--levels", default="1,2,5,10,15,20")
    parser.add_argument("--seeds", default="700000-700019")
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--delay", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--random-directions", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime frightened-ghost direction table (.npy); never committed",
    )
    args = parser.parse_args(argv)
    summary = evaluate(
        args.policy,
        args.board,
        parse_levels(args.levels),
        parse_seeds(args.seeds),
        sticky=args.sticky,
        delay=args.delay,
        max_steps=args.max_steps,
        workers=args.workers,
        random_directions=load_random_directions(args.random_directions),
    )
    print(json.dumps(summary["levels"], indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
