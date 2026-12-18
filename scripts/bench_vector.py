"""Benchmark vectorized Killscreen envs: N headless MAME processes in parallel.

Usage: KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/bench_vector.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from killscreen.vec import make_vector_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", default="1,4,8,16")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--frame-skip", type=int, default=4)
    args = parser.parse_args()

    for n in [int(x) for x in args.num_envs.split(",")]:
        env = make_vector_env(
            "pacman", n, frame_skip=args.frame_skip, start_delay_max_frames=0
        )
        try:
            env.reset(seed=list(range(n)))
            env.action_space.seed(0)
            actions = np.stack([env.action_space.sample() for _ in range(args.steps)])
            t0 = time.perf_counter()
            for i in range(args.steps):
                env.step(actions[i])
            elapsed = time.perf_counter() - t0
        finally:
            env.close()
        total_steps = args.steps * n
        print(
            f"N={n:2d}  steps/s={total_steps / elapsed:8.1f}  "
            f"frames/s={total_steps * args.frame_skip / elapsed:9.1f}  "
            f"per-env steps/s={args.steps / elapsed:6.1f}"
        )


if __name__ == "__main__":
    main()
