"""Evaluate a learned checkpoint in the Pac-Man simulator without planner routes.

Loads an ActorCritic checkpoint (or another registered policy adapter) and
plays greedy or sampled episodes on the clean-room simulator with sticky
actions and a randomized start delay.  Records per-seed results plus death,
lives-lost, level-clear, sticky-override and missed-turn diagnostics.

Seeds come from an explicit --seeds list or from the reserved blocks in
sim/seed_blocks.json.  The final_test block requires --confirm-final-test.
Runtime output JSON must stay under gitignored runs/ or data/ or outside the
repository.

Example:
  PYTHONPATH=src .venv/bin/python scripts/eval_sim_learned.py \
      --policy checkpoints/pac21_sticky_best.pt \
      --board data/sim/board_l21.json \
      --random-directions /tmp/rng_cand.npy \
      --seed-block diagnostics --seed-count 20 --levels 21 \
      --mode greedy --out runs/sim_learned/diagnostics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from killscreen.sim_eval import (
    block_seeds,
    check_seed_conflicts,
    ensure_runtime_output,
    evaluate,
    load_random_directions,
    load_seed_manifest,
    parse_levels,
    parse_seeds,
)


def resolve_cli_seeds(args: argparse.Namespace) -> tuple[list[int], str | None, dict]:
    manifest = load_seed_manifest(args.seed_manifest)
    if args.seeds is not None:
        seeds = parse_seeds(args.seeds)
        check_seed_conflicts(
            seeds,
            manifest,
            allow_final=args.confirm_final_test,
            allow_spent=args.allow_spent_seeds,
        )
        return seeds, None, manifest
    name = args.seed_block or "diagnostics"
    seeds = block_seeds(
        name,
        manifest,
        count=args.seed_count,
        allow_final=args.confirm_final_test,
    )
    check_seed_conflicts(
        seeds,
        manifest,
        allow_final=args.confirm_final_test,
        allow_spent=args.allow_spent_seeds,
    )
    return seeds, name, manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--board", default="data/sim/board_l21.json")
    parser.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime frightened-ghost direction table (.npy); never committed",
    )
    parser.add_argument(
        "--levels",
        default=None,
        help="comma list or range of displayed levels (default: checkpoint start_level or 21)",
    )
    parser.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--delay", type=int, default=30, help="start delay max frames")
    parser.add_argument("--frame-skip", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=30000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", default=None, help="explicit seed list or ranges")
    parser.add_argument("--seed-block", default=None, help="named block from the seed manifest")
    parser.add_argument("--seed-count", type=int, default=None)
    parser.add_argument("--seed-manifest", type=Path, default=None)
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--allow-spent-seeds", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    out_path = ensure_runtime_output(args.out) if args.out is not None else None
    try:
        seeds, block_name, _manifest = resolve_cli_seeds(args)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    levels = parse_levels(args.levels) if args.levels is not None else None
    summary = evaluate(
        args.policy,
        args.board,
        levels,
        seeds,
        mode=args.mode,
        sticky=args.sticky,
        delay=args.delay,
        max_steps=args.max_steps,
        workers=args.workers,
        random_directions=load_random_directions(args.random_directions),
        frame_skip=args.frame_skip,
    )
    summary["seed_block"] = block_name
    print(json.dumps({"summary": summary["summary"], "levels": summary["levels"]}, indent=2))
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
