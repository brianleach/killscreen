"""Play Donkey Kong's barrel screen with a checkpoint and save the machine as the rivets start.

Writes one <seed>.sta per game that gets there, for `train_ppo.py --rivet-screen`. State files
hold parts of the ROM: keep them out of the repo.

Usage: python scripts/save_arrivals.py --policy checkpoints/dkong_champion.pt \
           --seeds 120000-120159 --out data/dkong_plans/arrivals
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from killscreen.dkong_rivet_route import on_rivets
from killscreen.env import KillscreenEnv


def save(seed: int, *, game: str, policy: Path, out: Path, max_steps: int) -> dict:
    import torch

    from killscreen.ppo import greedy_action, load_checkpoint

    torch.set_num_threads(1)
    model, meta = load_checkpoint(str(policy))
    if meta["obs_mode"] not in ("dkong", "dkong+rivets"):
        raise ValueError(f"{policy} plays from {meta['obs_mode']}, not the dkong view")
    env = KillscreenEnv(game, obs_mode=meta["obs_mode"])
    try:
        obs, _ = env.reset(seed=seed)
        for step in range(max_steps):
            state = env.last_state
            if on_rivets(state):
                env._bridge.save_state("arrival")
                env._bridge.keep_state("arrival", out / f"{seed}.sta")
                return {"seed": seed, "arrived": True, "steps": step, "lives": state["lives"]}
            obs, _, over, _, _ = env.step(greedy_action(model, obs))
            if over:
                break
        return {"seed": seed, "arrived": False}
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--seeds", required=True, help="first-last")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--game", default="dkong")
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    first, last = map(int, args.seeds.split("-"))
    args.out.mkdir(parents=True, exist_ok=True)
    work = partial(save, game=args.game, policy=args.policy, out=args.out, max_steps=args.max_steps)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(work, seed) for seed in range(first, last + 1)]):
            print(json.dumps(done.result()), flush=True)


if __name__ == "__main__":
    main()
