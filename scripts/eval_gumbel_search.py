"""Evaluate the L21+ learned-prior/value Gumbel search prototype.

`--sims 0` runs the pure spatial prior (argmax); positive values run the Rust Gumbel search
with a Python callback for leaf prior/value evaluation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from killscreen.sim_env import SimPacmanEnv
from killscreen.sim_eval import ensure_runtime_output, parse_seeds
from killscreen.spatial_prior import load_spatial_prior, make_prior_value_callback


def play_seed(args, seed: int, callback, directions) -> dict:
    env = SimPacmanEnv(
        args.board,
        level=21,
        sticky_action_prob=args.sticky,
        start_delay_max_frames=args.delay,
        frame_skip=4,
        obs_mode="maze",
        random_directions=directions,
        end_on_level_clear=True,
    )
    obs, info = env.reset(seed=seed)
    start_level = int(env.last_state["level"])
    start_lives = int(env.last_state["lives"])
    lives = start_lives
    lives_lost = 0
    cleared = False
    steps = 0
    began = time.perf_counter()
    while steps < args.max_steps:
        state = env.last_state
        live = state["level_substate"] == 3 and not state["death_flag"]
        if live:
            last_action = int(env._last_action)
            last_requested = int(env._last_requested_action)
            last_override = bool(env._last_sticky_override)
            if args.sims == 0:
                payload = env._sim.feature_bytes(last_action, last_requested, last_override)
                probs, _value = callback(payload, last_action)
                action = int(np.argmax(probs))
            else:
                out = env._sim.gumbel_action_with_model(
                    last_action,
                    last_requested,
                    last_override,
                    callback,
                    sims=args.sims,
                    action_frames=4,
                    sticky_prob=args.sticky,
                    seed=(seed * 100003 + steps * 17 + 1) & ((1 << 63) - 1),
                    c_puct=args.c_puct,
                    max_depth=args.max_depth,
                )
                action = int(out["action"])
        else:
            action = 0
        obs, _reward, terminated, truncated, info = env.step(action)
        steps += 1
        now_lives = int(info.get("lives", lives))
        if now_lives < lives:
            lives_lost += lives - now_lives
        lives = now_lives
        if terminated or truncated:
            final_level = int(info.get("level", start_level))
            cleared = final_level > start_level and int(info.get("lives", lives)) > 0
            break
    seconds = time.perf_counter() - began
    env.close()
    return {
        "seed": seed,
        "cleared": bool(cleared),
        "zero_death_clear": bool(cleared and lives_lost == 0),
        "lives_lost": int(lives_lost),
        "steps": steps,
        "score": int(info.get("score", 0)),
        "seconds": round(seconds, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--board", type=Path, default=Path("data/sim/board_l21.json"))
    parser.add_argument("--random-directions", type=Path, default=None)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--sims", type=int, default=16)
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--delay", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out is not None:
        ensure_runtime_output(args.out)
    torch.set_num_threads(1)
    model, _meta = load_spatial_prior(args.policy, device=args.device)
    callback = make_prior_value_callback(model, device=args.device)
    directions = (
        None if args.random_directions is None else np.load(args.random_directions).reshape(-1)
    )
    rows = []
    for seed in parse_seeds(args.seeds):
        row = play_seed(args, seed, callback, directions)
        rows.append(row)
        print(json.dumps(row), flush=True)
    games = len(rows)
    summary = {
        "games": games,
        "cleared": sum(r["cleared"] for r in rows),
        "zero_death_clears": sum(r["zero_death_clear"] for r in rows),
        "mean_lives_lost": sum(r["lives_lost"] for r in rows) / games,
        "mean_steps": sum(r["steps"] for r in rows) / games,
        "sims": args.sims,
        "sticky": args.sticky,
        "delay": args.delay,
    }
    print(json.dumps({"summary": summary}, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "episodes": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
