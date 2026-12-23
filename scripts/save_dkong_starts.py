"""Save machines from a checkpoint's Donkey Kong games, for train_ppo.py --starts.

For every life lost on the first screen it keeps the machine at each of --leads steps before,
and one at a random step of every life. With --rivets it keeps those of the rivet screen, and
only the ones before a lost life, as `RivetScreen` ends an episode with the life for every start
file. The files hold the game's memory: never commit them.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/save_dkong_starts.py \
      --policy checkpoints/dkong_champion.pt --seeds 250000-250249 --out data/dkong_starts
"""

from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

from killscreen.dkong_rivet_route import on_rivets
from killscreen.dkong_route import playing
from killscreen.eval import parse_seeds

MAX_STEPS = 6000


def play(policy: str, seed: int, out: Path, leads: tuple[int, ...], *, rivets: bool) -> list[str]:
    """Play one game up to the end of the screen in a new MAME process; names of the files
    written."""
    import torch

    from killscreen.env import KillscreenEnv
    from killscreen.ppo import greedy_action, load_checkpoint

    torch.set_num_threads(1)
    model, meta = load_checkpoint(policy, device="cpu")
    env = KillscreenEnv("dkong", obs_mode=meta["obs_mode"])
    ring, written, life = max(leads) + 1, [], []
    in_play = on_rivets if rivets else playing

    def keep(step: int, why: str) -> None:
        name = f"{seed}_{step:04d}_{why}.sta"
        shutil.copyfile(env._bridge._state_path(f"ring{step % ring}"), out / name)
        written.append(name)

    try:
        obs, _ = env.reset(seed=seed)
        any_step = int(env.np_random.integers(10, 250))
        for step in range(MAX_STEPS):
            before = env.last_state
            if in_play(before):
                env._bridge.save_state(f"ring{step % ring}")
                life.append(step)
            obs, _, over, _, _ = env.step(greedy_action(model, obs))
            state = env.last_state
            if in_play(before) and len(life) == any_step and not rivets:
                keep(step, "any")
            if state["screen"] != before["screen"] and (before["screen"] == 4 or not rivets):
                break
            if state["lives"] < before["lives"]:
                for lead in leads:
                    if len(life) > lead:
                        keep(life[-1] - lead, f"lost{lead}")
                life = []
                any_step = int(env.np_random.integers(10, 250))
            if over:
                break
        return written
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--seeds", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--leads", type=int, nargs="+", default=[20, 30, 45])
    parser.add_argument("--rivets", action="store_true", help="needs a joined checkpoint")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(play, args.policy, seed, args.out, tuple(args.leads), rivets=args.rivets)
            for seed in parse_seeds(args.seeds)
        ]
        for done, job in enumerate(as_completed(jobs), 1):
            print(f"{done}/{len(jobs)}", *job.result(), flush=True)


if __name__ == "__main__":
    main()
