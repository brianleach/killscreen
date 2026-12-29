"""Evaluate a learned Pac-Man checkpoint in live MAME by level.

Loads checkpoints through killscreen.sim_eval.load_policy_adapter, including
recurrent PPO checkpoints from scripts/train_sim_rl.py, resets hidden state once
per episode, and plays through KillscreenEnv with the checkpoint's obs_mode and
frame_skip settings.  Uses sticky actions and a randomized start delay through
PacmanStart, checks seed blocks from sim/seed_blocks.json, and writes per-level
JSON files whose episode rows match scripts/compare_sim_mame.py.

Runtime output must stay under gitignored runs/ or data/ or outside the
repository.  Board/ROM paths come from KILLSCREEN_ROM_PATH.

Example:
  PYTHONPATH=src .venv/bin/python scripts/eval_mame_learned.py \
      --policy checkpoints/pacman_sim_rl_champion.pt \
      --levels 21 --seed-block selection --seed-count 20 \
      --sticky 0.25 --delay 30 --workers 3 \
      --out-dir runs/mame_learned
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from killscreen.mame_eval import resolve_eval_seeds, run_level
from killscreen.sim_eval import (
    ensure_runtime_output,
    load_policy_adapter,
    parse_levels,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument(
        "--levels",
        default=None,
        help="comma list or range of displayed levels (default: checkpoint start_level or 21)",
    )
    parser.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
    parser.add_argument(
        "--sticky-action-prob",
        "--sticky",
        dest="sticky_action_prob",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--start-delay-max-frames",
        "--delay",
        dest="start_delay_max_frames",
        type=int,
        default=30,
    )
    parser.add_argument("--max-steps", type=int, default=30_000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", default=None, help="explicit seed list or ranges")
    parser.add_argument("--seed-block", default=None, help="named block from the seed manifest")
    parser.add_argument("--seed-count", type=int, default=None)
    parser.add_argument("--seed-manifest", type=Path, default=None)
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--allow-spent-seeds", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args(argv)

    try:
        out_dir = ensure_runtime_output(args.out_dir)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        seeds, block_name = resolve_eval_seeds(
            seeds=args.seeds,
            seed_block=args.seed_block,
            seed_count=args.seed_count,
            seed_manifest=args.seed_manifest,
            confirm_final_test=args.confirm_final_test,
            allow_spent_seeds=args.allow_spent_seeds,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    adapter, meta = load_policy_adapter(args.policy, device=args.device)
    levels = (
        parse_levels(args.levels)
        if args.levels is not None
        else [int(meta.get("start_level") or 21)]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.policy).stem
    for level in levels:
        result = run_level(
            args.policy,
            level,
            seeds,
            mode=args.mode,
            sticky=args.sticky_action_prob,
            delay=args.start_delay_max_frames,
            max_steps=args.max_steps,
            workers=args.workers,
            device=args.device,
            adapter=adapter,
            meta=meta,
        )
        result["seed_block"] = block_name
        result["policy_meta"] = meta
        path = out_dir / f"{tag}_L{level}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
