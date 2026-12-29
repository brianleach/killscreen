"""Run MAME level evaluations without the start-level summary bug in eval.py.

Uses the same play_games path as scripts/eval_policy.py and writes raw episodes
plus simple per-level aggregates.  Board/ROM paths come from KILLSCREEN_ROM_PATH.
Loads checkpoints through killscreen.ppo, so this path is for non-recurrent
checkpoints; use scripts/eval_mame_learned.py for learned and recurrent PPO
checkpoints with seed-block guards.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from killscreen.eval import checkpoint_policy, env_settings, parse_seeds, play_games
from killscreen.ppo import load_checkpoint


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


def _worker(job: tuple) -> list[dict]:
    import torch

    policy, seeds, level, env_kwargs, options = job
    torch.set_num_threads(1)
    model, _ = load_checkpoint(policy, device="cpu")
    factory = lambda seed: checkpoint_policy(model, device="cpu")  # noqa: E731
    return play_games(
        "pacman",
        factory,
        seeds,
        start_level=level,
        stop_after_level=level,
        **options,
        **env_kwargs,
    )


def run_level(
    policy: str,
    level: int,
    seeds: list[int],
    *,
    sticky: float,
    delay: int,
    max_steps: int,
    workers: int,
) -> dict:
    _, meta = load_checkpoint(policy, device="cpu")
    env_kwargs = {k: v for k, v in env_settings(meta).items() if k != "start_level"} | {
        "sticky_action_prob": sticky,
        "start_delay_max_frames": delay,
    }
    options = {"max_steps": max_steps, "record_dir": None}
    if workers <= 1:
        episodes = _worker((policy, seeds, level, env_kwargs, options))
    else:
        chunks = [seeds[i :: workers] for i in range(workers)]
        jobs = [(policy, chunk, level, env_kwargs, options) for chunk in chunks if chunk]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            episodes = [episode for group in pool.map(_worker, jobs) for episode in group]
    episodes.sort(key=lambda e: e["seed"])
    cleared = sum(int(e.get("levels_cleared", 0)) > 0 for e in episodes)
    lives = [int(e.get("lives_lost_total", 0)) for e in episodes]
    return {
        "policy": policy,
        "level": level,
        "seeds": seeds,
        "episodes": episodes,
        "summary": {
            "games": len(episodes),
            "cleared": cleared,
            "clear_rate": cleared / max(1, len(episodes)),
            "mean_lives_lost": sum(lives) / max(1, len(lives)),
            "mean_steps": sum(e.get("steps", 0) for e in episodes) / max(1, len(episodes)),
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--levels", default="1,2,5,10,15,20")
    parser.add_argument("--seeds", default="700000-700004")
    parser.add_argument("--sticky-action-prob", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.policy).stem
    for level in parse_levels(args.levels):
        result = run_level(
            args.policy,
            level,
            parse_seeds(args.seeds),
            sticky=args.sticky_action_prob,
            delay=args.start_delay_max_frames,
            max_steps=args.max_steps,
            workers=args.workers,
        )
        path = args.out_dir / f"{tag}_L{level}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
