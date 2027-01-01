"""Champion/candidate gate: compare two checkpoints on fixed held-out seeds.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/gate.py \
      --candidate checkpoints/<run>/step_0005000.pt --promote
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from killscreen.env import resolve_game
from killscreen.eval import (
    checkpoint_policy,
    compare_summaries,
    env_settings,
    evaluate_policy,
    gate_report,
    parse_seeds,
)
from killscreen.ppo import auto_device, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def eval_ckpt(
    path: Path, seeds: list[int], args: argparse.Namespace, start_level: int | None
) -> dict:
    device = auto_device()
    model, meta = load_checkpoint(str(path), device=device)
    summary = evaluate_policy(
        meta["game"],
        lambda seed: checkpoint_policy(model, device=device),
        seeds,
        **env_settings(meta) | {"start_level": start_level},
        sticky_action_prob=args.sticky_action_prob,
        start_delay_max_frames=args.start_delay_max_frames,
        max_steps=args.max_steps,
    )
    summary["label"] = str(path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--champion", default=None)
    parser.add_argument("--seeds", default="10000-10019")
    parser.add_argument("--sticky-action-prob", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument(
        "--promote", action="store_true", help="copy candidate over champion if it wins"
    )
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    cand_path = Path(args.candidate)
    cand_model, cand_meta = load_checkpoint(str(cand_path), device="cpu")
    del cand_model
    game_name = resolve_game(cand_meta["game"]).name
    default_champ = ROOT / "checkpoints" / f"{game_name}_champion.pt"
    champ_path = Path(args.champion) if args.champion else default_champ
    # The highest level decides first, so both must start on the same one.
    start = cand_meta.get("start_level")
    candidate = eval_ckpt(cand_path, seeds, args, start)
    champion = eval_ckpt(champ_path, seeds, args, start) if champ_path.exists() else None
    promote, reason = compare_summaries(candidate, champion)
    report = gate_report(
        candidate["label"],
        candidate,
        champion["label"] if champion else None,
        champion,
        promote,
        reason,
        seeds,
    )
    print(report)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report)
        print(f"report written: {args.report}")
    if args.promote and promote:
        shutil.copyfile(cand_path, champ_path)
        print(f"promoted: {cand_path} -> {champ_path}")


if __name__ == "__main__":
    main()
