"""Champion/candidate gate for Pac-Man simulator checkpoints.

Evaluates a candidate and the current champion on the same held-out simulator
seeds, writes a markdown gate report under ``reports/``, and optionally promotes
the candidate. The default seed source is the reserved ``selection`` block so
the final test block stays untouched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from killscreen.sim_eval import load_random_directions
from killscreen.sim_gate import (
    DEFAULT_CHAMPION,
    checkpoint_step,
    compare_summaries,
    evaluate_checkpoint,
    gate_report,
    resolve_seeds,
    run_gate,
)

ROOT = Path(__file__).resolve().parents[1]

__all__ = [
    "DEFAULT_CHAMPION",
    "ROOT",
    "checkpoint_step",
    "compare_summaries",
    "eval_checkpoint",
    "gate_report",
    "main",
    "resolve_seeds",
]


def eval_checkpoint(
    path: Path, args: argparse.Namespace, seeds: list[int], levels: list[int] | None
) -> dict:
    return evaluate_checkpoint(
        path,
        board=args.board,
        seeds=seeds,
        levels=levels,
        mode=args.mode,
        sticky=args.sticky,
        delay=args.delay,
        max_steps=args.max_steps,
        workers=args.workers,
        random_directions=load_random_directions(args.random_directions),
        frame_skip=args.frame_skip,
    )


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--candidate", required=True, type=Path)
    out.add_argument("--champion", type=Path, default=DEFAULT_CHAMPION)
    out.add_argument("--board", default="data/sim/board_l21.json")
    out.add_argument("--random-directions", type=Path, default=None)
    out.add_argument("--levels", default=None)
    out.add_argument("--mode", choices=("greedy", "sampled"), default="greedy")
    out.add_argument("--sticky", type=float, default=0.25)
    out.add_argument("--delay", type=int, default=30)
    out.add_argument("--frame-skip", type=int, default=None)
    out.add_argument("--max-steps", type=int, default=30000)
    out.add_argument("--workers", type=int, default=4)
    out.add_argument("--seeds", default=None)
    out.add_argument("--seed-block", default="selection")
    out.add_argument("--seed-count", type=int, default=20)
    out.add_argument("--seed-manifest", type=Path, default=None)
    out.add_argument("--confirm-final-test", action="store_true")
    out.add_argument("--allow-spent-seeds", action="store_true")
    out.add_argument("--report", type=Path, default=None)
    out.add_argument("--run-name", default=None)
    out.add_argument("--log", type=Path, default=None)
    out.add_argument("--promote", action="store_true")
    return out


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    try:
        run_gate(
            args.candidate,
            champion=args.champion,
            board=args.board,
            random_directions=load_random_directions(args.random_directions),
            levels=args.levels,
            seeds=args.seeds,
            seed_block=args.seed_block,
            seed_count=args.seed_count,
            seed_manifest=args.seed_manifest,
            confirm_final_test=args.confirm_final_test,
            allow_spent_seeds=args.allow_spent_seeds,
            mode=args.mode,
            sticky=args.sticky,
            delay=args.delay,
            frame_skip=args.frame_skip,
            max_steps=args.max_steps,
            workers=args.workers,
            report=args.report,
            run_name=args.run_name,
            log=args.log,
            promote=args.promote,
        )
    except ValueError as exc:
        parser().error(str(exc))


if __name__ == "__main__":
    main()
