"""Benchmark the Rust simulator batch path and the heuristic Gumbel search prototype.

Runtime board data is never committed; pass a board JSON extracted from a live session.
Example: python scripts/bench_sim_search.py --board data/sim/board_l21.json
"""

import argparse
import time
from pathlib import Path

import killscreen_sim as ks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", type=Path, default=Path("data/sim/board_l21.json"))
    parser.add_argument("--level", type=int, default=21)
    parser.add_argument("--frames", type=int, default=4)
    args = parser.parse_args()
    board = args.board.read_text()
    for count, steps in ((1, 5000), (16, 1000), (64, 500), (256, 200)):
        batch = ks.PyBatchSim(board, args.level, count)
        seconds = batch.bench_steps(steps, args.frames, 123)
        print(
            f"batch N={count:3d} steps={steps}: {seconds:.3f}s  "
            f"{count * steps / seconds:,.0f} sim steps/s"
        )
    for sims in (8, 16, 32):
        sim = ks.PySim(board, args.level)
        for _ in range(5):
            sim.step(0, args.frames)
        calls = 200
        began = time.perf_counter()
        for i in range(calls):
            out = sim.gumbel_action(
                i % 5,
                sims=sims,
                action_frames=args.frames,
                sticky_prob=0.25,
                seed=123 + i,
                c_puct=1.5,
                max_depth=16,
            )
            sim.step(out["action"], args.frames)
        elapsed = (time.perf_counter() - began) / calls
        print(f"gumbel sims={sims}: {elapsed * 1000:.2f} ms/decision")


if __name__ == "__main__":
    main()
