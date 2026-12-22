"""Evaluate Donkey Kong checkpoints with the sampled policy and DK metrics.

It samples from the policy unless --greedy is given: greedy play scores 0 for the
checkpoints trained without the teacher. It reports score, true height (jumps
excluded), steps spent on a ladder, screens cleared and level.

Usage: KILLSCREEN_ROM_PATH=... uv run python scripts/eval_dk_sample.py \
    checkpoints/ppo_dkong_route/step_5996544.pt --seeds 10000-10019
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from killscreen.env import KillscreenEnv
from killscreen.eval import parse_seeds, run_episode, summarize
from killscreen.ppo import _obs_to_tensor, load_checkpoint


def policy_for(model, *, greedy: bool):
    def policy(obs, info):
        with torch.no_grad():
            t = _obs_to_tensor(obs, torch.device("cpu"))
            t = (
                t.unsqueeze(0)
                if not isinstance(t, dict)
                else {k: v.unsqueeze(0) for k, v in t.items()}
            )
            logits = model.actor(t)
            if greedy:
                return int(logits.argmax(-1).item())
            return int(torch.distributions.Categorical(logits=logits).sample().item())

    return policy


def evaluate(
    ckpt: Path,
    seeds: list[int],
    *,
    max_steps: int,
    sticky: float,
    delay: int,
    greedy: bool,
) -> dict:
    model, meta = load_checkpoint(str(ckpt), device="cpu")
    env = KillscreenEnv(
        "dkong",
        obs_mode=meta["obs_mode"],
        frame_skip=meta["frame_skip"],
        stack_frames=meta["stack_frames"],
        obs_size=tuple(meta["obs_size"]),
        downscale=meta["downscale"],
        sticky_action_prob=sticky,
        start_delay_max_frames=delay,
    )
    episodes = []
    try:
        for seed in seeds:
            torch.manual_seed(seed)
            episodes.append(
                run_episode(env, policy_for(model, greedy=greedy), seed, max_steps=max_steps)
            )
    finally:
        env.close()
    summary = summarize(episodes)
    summary["label"] = str(ckpt)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--seeds", default="10000-10019")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--sticky-action-prob", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    results = []
    for ckpt in args.checkpoints:
        summary = evaluate(
            ckpt,
            seeds,
            max_steps=args.max_steps,
            sticky=args.sticky_action_prob,
            delay=args.start_delay_max_frames,
            greedy=args.greedy,
        )
        results.append(summary)
        print(
            f"{ckpt}: score {summary['mean_score']:.1f}  "
            f"height {summary['mean_max_height']:.1f}  "
            f"ladder steps {summary['mean_ladder_steps']:.1f}  "
            f"games with ladder {summary['episodes_with_ladder']}/{len(seeds)}  "
            f"screens {summary['mean_screens_cleared']:.2f}  "
            f"level max {summary['max_highest_level']:.0f}  "
            f"steps {summary['mean_steps']:.0f}",
            flush=True,
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
