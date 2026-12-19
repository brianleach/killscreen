"""Milestone 1 smoke test: random agent plays 1,000 lockstep steps on Pac-Man.

Usage: KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/smoke_random.py
"""

from __future__ import annotations

import argparse
import random
import time

from killscreen.mame import MameBridge

ACTIONS = ["noop", "up", "down", "left", "right"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--romset", default="pacman")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    with MameBridge(args.romset) as bridge:
        info = bridge.info()
        print(f"screen: {info.width}x{info.height} rotation={info.rotation}")

        # Wait out the boot attract loop, then coin up and start a game.
        bridge.step("noop", 360)
        bridge.step("coin", 10)
        bridge.step("noop", 20)
        bridge.step("start", 10)
        bridge.step("noop", 480)

        t0 = time.perf_counter()
        changed = 0
        prev = None
        for _ in range(args.steps):
            action = rng.choice(ACTIONS)
            _, pixels, _ = bridge.step(action, args.frames)
            if prev is not None and not (pixels == prev).all():
                changed += 1
            prev = pixels
        elapsed = time.perf_counter() - t0

    print(f"steps: {args.steps} x {args.frames} frames")
    print(f"frames changed between steps: {changed}/{args.steps - 1}")
    print(f"elapsed: {elapsed:.2f}s")
    print(f"steps/s: {args.steps / elapsed:.1f}")
    print(f"emulated frames/s: {args.steps * args.frames / elapsed:.1f}")


if __name__ == "__main__":
    main()
