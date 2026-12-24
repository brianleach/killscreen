"""Evaluate a random policy or a PPO checkpoint; optionally record a video or MAME inputs.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/eval_policy.py \
      --policy random --seeds 10000-10019
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/eval_policy.py \
      --policy checkpoints/pacman_champion.pt --seeds 10000-10019 --video runs/champion.mp4
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/eval_policy.py \
      --policy checkpoints/pacman_champion.pt --seeds 10000-10019 --record data/inputs
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from killscreen.env import resolve_game, view_timing
from killscreen.eval import (
    checkpoint_policy,
    env_settings,
    evaluate_policy,
    parse_seeds,
    random_policy,
    recording_file,
    summarize,
)
from killscreen.features import BARREL_VIEWS
from killscreen.frogger_ahead import FROGGER_VIEWS
from killscreen.ppo import auto_device, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def _eval_seeds(job: tuple) -> list[dict]:
    """Worker for --workers: the episodes of a seed chunk."""
    import torch

    policy, seeds, game, env_kwargs, options = job
    if policy == "random":
        game_def = resolve_game(game)
        policy_factory = lambda seed: random_policy(len(game_def.actions), seed=seed)  # noqa: E731
    else:
        torch.set_num_threads(1)
        model, _ = load_checkpoint(policy, device="cpu")
        policy_factory = lambda seed: checkpoint_policy(model, device="cpu")  # noqa: E731
    return evaluate_policy(game, policy_factory, seeds, **options, **env_kwargs)["episodes"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True, help="'random' or a checkpoint path")
    parser.add_argument("--game", default="pacman")
    parser.add_argument("--seeds", default="10000-10019")
    parser.add_argument("--sticky-action-prob", type=float, default=0.0)
    parser.add_argument("--start-delay-max-frames", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--stop-after-level", type=int, help="end a game once this is cleared")
    parser.add_argument("--workers", type=int, default=1, help="parallel envs (no video)")
    parser.add_argument(
        "--video", default=None, help="mp4 output path (first seed or --video-seed)"
    )
    parser.add_argument("--video-seed", type=int, default=None)
    parser.add_argument(
        "--record",
        type=Path,
        metavar="DIR",
        help="write each game to DIR/GAME_SEED.inp for MAME's -playback. Each game gets a new MAME "
        "process and no soft reset, so a Donkey Kong seed plays another game than without this",
    )
    parser.add_argument("--out", default=None, help="optional JSON summary path")
    # Used only for the random policy; checkpoints carry their own env settings.
    parser.add_argument(
        "--obs-mode",
        default="pixels+ram",
        choices=[
            "pixels",
            "pixels+ram",
            "maze",
            "maze_ahead",
            *BARREL_VIEWS,
            *FROGGER_VIEWS,
            "qbert",
        ],
    )
    parser.add_argument("--frame-skip", type=int, help="default: what the view was made for")
    parser.add_argument("--stack-frames", type=int, default=4)
    parser.add_argument("--obs-size", default="84x84")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    if args.record:
        if len(set(seeds)) < len(seeds):
            raise SystemExit("--record needs every seed only once")
        files = [recording_file(args.record, args.game, seed) for seed in seeds]
        if taken := [str(file) for file in files if file.exists()]:
            raise SystemExit(f"--record does not overwrite: {', '.join(taken)}")
    obs_h, obs_w = (int(x) for x in args.obs_size.split("x"))

    if args.policy == "random":
        game_def = resolve_game(args.game)
        policy_factory = lambda seed: random_policy(len(game_def.actions), seed=seed)  # noqa: E731
        env_kwargs = {
            "obs_mode": args.obs_mode,
            "stack_frames": args.stack_frames,
            "obs_size": (obs_h, obs_w),
            **view_timing(args.obs_mode),
        }
        if args.frame_skip:
            env_kwargs["frame_skip"] = args.frame_skip
        label = "random"
    else:
        device = auto_device()
        model, meta = load_checkpoint(args.policy, device=device)
        policy_factory = lambda seed: checkpoint_policy(model, device=device)  # noqa: E731
        env_kwargs = env_settings(meta)
        label = args.policy
    env_kwargs.update(
        sticky_action_prob=args.sticky_action_prob,
        start_delay_max_frames=args.start_delay_max_frames,
    )

    options = {
        "max_steps": args.max_steps,
        "stop_after_level": args.stop_after_level,
        "record_dir": args.record,
    }
    if args.workers > 1:
        if args.video:
            raise SystemExit("--video needs --workers 1")
        chunks = [seeds[i :: args.workers] for i in range(args.workers)]
        jobs = [(args.policy, chunk, args.game, env_kwargs, options) for chunk in chunks if chunk]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            episodes = [episode for group in pool.map(_eval_seeds, jobs) for episode in group]
        episodes.sort(key=lambda e: e["seed"])
        summary = summarize(episodes)
        summary["label"] = label
    else:
        summary = evaluate_policy(
            args.game,
            policy_factory,
            seeds,
            **options,
            video_path=args.video,
            video_seed=args.video_seed,
            **env_kwargs,
        )
        summary["label"] = label

    print(f"policy: {label}  seeds: {len(seeds)}  game: {args.game}")
    unit = "level" if summary["rounds_per_level"] == 1 else "round"
    print(
        f"highest {unit}  mean {summary['mean_highest_level']:.2f}  "
        f"max {summary['max_highest_level']:.0f}"
    )
    print(f"score          mean {summary['mean_score']:.1f}  median {summary['median_score']:.1f}")
    print(
        f"dots eaten     mean {summary['mean_dots_eaten']:.1f}  "
        f"level 1 dots mean {summary['mean_level1_dots']:.1f}  "
        f"ghosts eaten mean {summary['mean_ghosts_eaten']:.2f}"
    )
    print(
        f"{unit}s cleared mean {summary['mean_levels_cleared']:.2f}  "
        f"steps mean {summary['mean_steps']:.0f}"
    )
    print(
        f"level 1 cleared {summary['level1_clears']}/{len(seeds)}  "
        f"with at least 2 of the starting lives left {summary['two_plus_lives']}  "
        f"clean level 1 {summary['clean_level1']}  "
        f"level 2 cleared {summary['level2_clears']}"
    )
    by_level = ", ".join(f"{n}: {games}" for n, games in summary["level_clears"].items())
    print(f"games that cleared each level  {by_level or 'none'}")
    if unit == "round":
        print(f"games that cleared each round  {summary['round_clears']}")
    if summary["frogs_lost"]:
        print(f"frogs lost  {summary['frogs_lost']}")
    if summary["lives_lost"]:
        print(f"lives lost to  {summary['lives_lost']}")
    if (
        summary["mean_max_height"]
        or summary["mean_ladder_steps"]
        or summary["mean_screens_cleared"]
    ):
        print(
            f"true height mean {summary['mean_max_height']:.1f}  "
            f"ladder steps mean {summary['mean_ladder_steps']:.1f}  "
            f"games with ladder {summary['episodes_with_ladder']}/{len(seeds)}  "
            f"screens cleared mean {summary['mean_screens_cleared']:.2f}"
        )
        print(
            f"first screen cleared {summary['first_screen_clears']}/{len(seeds)}  "
            f"with 2+ lives {summary['first_screen_two_plus_lives']}  "
            f"clean {summary['first_screen_clean']}"
        )
    for name, reached in summary["reached_by_screen"].items():
        cleared = summary["cleared_by_screen"][name]
        print(f"level-screen {name}: reached {reached}, cleared {cleared}")
    print(
        f"return         mean {summary['mean_return']:.1f}  "
        f"per-seed highest {unit}s: {[e['highest_level'] for e in summary['episodes']]}"
    )
    if args.video:
        print(f"video: {args.video}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
