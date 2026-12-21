"""Generate Donkey Kong demonstrations from a small hand-written teacher.

The teacher follows the level-1 ladder route, jumps barrels on its girder and
avoids climbing into a barrel above it. It is not a strong player; it produces
climbing and jumping examples for pretraining a policy on obs_mode="dkong".

Usage: KILLSCREEN_ROM_PATH=... uv run python scripts/collect_dkong_teacher.py \
    --seeds 80000-80099 --out data/dkong_teacher
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

# (x, y to reach) for the full ladders up the first barrel screen. The fifth is the
# one at x=203: the ladder at x=107 is broken and Mario stops on it near y=95.
ROUTE = ((203, 211), (115, 181), (131, 149), (91, 117), (203, 87), (147, 56))


def teacher_action(state: dict[str, int], target: int, actions: dict[str, int]) -> tuple[int, int]:
    mx, my = state["mario_x"], state["mario_y"]
    barrels = [
        (state[f"barrel_{i}_x"], state[f"barrel_{i}_y"])
        for i in range(10)
        if state[f"barrel_{i}_status"]
    ]
    if state["mario_on_ladder"]:
        if any(abs(bx - mx) <= 8 and 0 < my - by < 100 for bx, by in barrels):
            return actions["down"], target
        return actions["up"], target
    if my >= 235 and target > 0:
        target = 0
    tx, ty = ROUTE[target]
    if my <= ty and abs(mx - tx) <= 20:
        target = min(target + 1, len(ROUTE) - 1)
        tx, ty = ROUTE[target]
    for bx, by in barrels:
        if abs(by - my) <= 10 and abs(bx - mx) <= 32:
            jump = "jump_right" if bx >= mx else "jump_left"
            return actions[jump], target
    if abs(mx - tx) <= 3:
        if any(abs(bx - tx) <= 8 and 0 < my - by < 100 for bx, by in barrels):
            return actions["noop"], target
        return actions["up"], target
    move = "right" if mx < tx else "left"
    return actions[move], target


def play(
    seed: int,
    *,
    out: Path,
    max_steps: int,
    sticky: float,
    delay: int,
) -> dict:
    from killscreen.env import KillscreenEnv

    env = KillscreenEnv(
        "dkong",
        obs_mode="dkong",
        sticky_action_prob=sticky,
        start_delay_max_frames=delay,
    )
    actions = {name: i for i, name in enumerate(env.game.action_names())}
    keys = env.game.state_keys()
    obs, _ = env.reset(seed=seed)
    state = env.last_state
    states = [[state[k] for k in keys]]
    rows, chosen, target = [], [], 0
    min_y = state["mario_y"]
    for _ in range(max_steps):
        if state["mario_alive"] == 0:
            action = 0
        else:
            action, target = teacher_action(state, target, actions)
        rows.append(obs)
        chosen.append(action)
        obs, _, terminated, truncated, _ = env.step(action)
        state = env.last_state
        states.append([state[k] for k in keys])
        if state["mario_alive"]:
            min_y = min(min_y, state["mario_y"])
        if terminated or truncated:
            break
    env.close()
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "dkong.npy", np.array(rows, dtype=np.float32))
    np.save(folder / "actions.npy", np.array(chosen, dtype=np.int64))
    np.save(folder / "states.npy", np.array(states, dtype=np.int64))
    np.save(folder / "keys.npy", np.array(keys))
    return {
        "seed": seed,
        "steps": len(chosen),
        "score": state["score"],
        "level": state["level"],
        "screen": state["screen"],
        "min_y": min_y,
        "lives": state["lives"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True, help="first-last")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=2500)
    parser.add_argument("--sticky-action-prob", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    first, last = map(int, args.seeds.split("-"))
    jobs = [
        (seed, args.out, args.max_steps, args.sticky_action_prob, args.start_delay_max_frames)
        for seed in range(first, last + 1)
    ]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(play, seed, out=out, max_steps=steps, sticky=sticky, delay=delay)
                   for seed, out, steps, sticky, delay in jobs]
        for future in futures:
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
