"""Export (text state -> PPO teacher action) rows for Flywheel distillation.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/export_teacher.py \
      --checkpoint checkpoints/pacman_champion.pt \
      --train-out data/pacman_distill/train.jsonl \
      --eval-out data/pacman_distill/eval.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path

from killscreen.distill import export_rows, write_rows
from killscreen.env import resolve_game
from killscreen.eval import checkpoint_policy, parse_seeds
from killscreen.ppo import auto_device, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="pacman")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--train-seeds", default="20000-20019")
    parser.add_argument("--train-max-steps", type=int, default=1500)
    parser.add_argument("--train-max-rows", type=int, default=20000)
    parser.add_argument("--eval-seeds", default="30000-30014")
    parser.add_argument("--eval-max-steps", type=int, default=1000)
    parser.add_argument("--eval-max-rows", type=int, default=250)
    parser.add_argument("--sticky-action-prob", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--train-out", default=str(ROOT / "data/pacman_distill/train.jsonl"))
    parser.add_argument("--eval-out", default=str(ROOT / "data/pacman_distill/eval.jsonl"))
    args = parser.parse_args()

    game_name = resolve_game(args.game).name
    checkpoint = args.checkpoint or str(ROOT / "checkpoints" / f"{game_name}_champion.pt")
    device = auto_device()
    model, meta = load_checkpoint(checkpoint, device=device)
    policy_factory = lambda seed: checkpoint_policy(model, device=device)  # noqa: E731

    train_rows = export_rows(
        meta["game"],
        policy_factory,
        parse_seeds(args.train_seeds),
        max_steps=args.train_max_steps,
        max_rows=args.train_max_rows,
        sticky_action_prob=args.sticky_action_prob,
        start_delay_max_frames=args.start_delay_max_frames,
        downscale=meta["downscale"],
    )
    eval_rows = export_rows(
        meta["game"],
        policy_factory,
        parse_seeds(args.eval_seeds),
        max_steps=args.eval_max_steps,
        max_rows=args.eval_max_rows,
        sticky_action_prob=args.sticky_action_prob,
        start_delay_max_frames=args.start_delay_max_frames,
        eval_rows=True,
        downscale=meta["downscale"],
    )

    # Keep eval prompts out of training and drop duplicate states.
    eval_prompts = {row["messages"][0]["content"] for row in eval_rows}
    seen: set[str] = set()
    deduped = []
    for row in train_rows:
        prompt = row["messages"][0]["content"]
        if prompt in eval_prompts or prompt in seen:
            continue
        seen.add(prompt)
        deduped.append(row)
    train_rows = deduped

    n_train = write_rows(args.train_out, train_rows)
    print(f"train rows: {n_train} (unique, eval-free) -> {args.train_out}")
    n_eval = write_rows(args.eval_out, eval_rows)
    print(f"eval rows: {n_eval} -> {args.eval_out}")


if __name__ == "__main__":
    main()
