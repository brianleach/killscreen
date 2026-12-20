"""Play games with the look-ahead planner and save them as training examples.

Writes the folders import_recordings.py does, so pretrain.py can read them. The
saved action is always the planner's, and `scores` holds what each open move was worth on
the steps it planned (NaN elsewhere). With --policy, that checkpoint plays part
of each game while the planner says what it should have done, so the examples
include the places the policy gets itself into. Examples come from the ROM: keep
them out of the repo.

Usage: python scripts/plan_games.py --seeds 80000-80099 --out data/plans/first
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from killscreen.env import KillscreenEnv
from killscreen.planner import Planner

TURN = 40


def load_policy(path: Path):
    import torch

    from killscreen.ppo import _obs_to_tensor, load_checkpoint

    torch.set_num_threads(1)
    model, meta = load_checkpoint(str(path))

    def act(obs) -> int:
        tensors = _obs_to_tensor(obs, torch.device("cpu"))
        with torch.no_grad():
            return int(model.actor({k: v[None] for k, v in tensors.items()}).argmax())

    return act, meta["downscale"]


def play(
    seed: int, *, game: str, out: Path, max_steps: int, policy: Path | None, policy_share: float
) -> dict:
    act, downscale = load_policy(policy) if policy else (None, "area")
    env = KillscreenEnv(game, obs_mode="pixels+ram", downscale=downscale, include_vram=True)
    planner = Planner(env, seed=seed)
    turns = np.random.default_rng([seed, 1])  # not the stream the env draws sticky actions from
    keys = env.game.state_keys()
    frames, ram, actions, scores, events = [], [], [], [], []
    obs, info = env.reset(seed=seed)
    states = [env.last_state]
    policy_turn = False
    for step in range(max_steps):
        state = states[-1]
        if step % TURN == 0:
            policy_turn = act is not None and turns.random() < policy_share
        if state["level_substate"] == 3 and not state["death_flag"]:
            wanted = planner.choose(env._last_action)
        else:
            planner.forget()
            wanted = 0
        worth = planner.scores or {}
        scores.append([worth.get(name, np.nan) for name in env.game.action_names()])
        frames.append(obs["pixels"][-1])
        ram.append(obs["ram"])
        actions.append(wanted)
        obs, _, over, _, info = env.step(act(obs) if policy_turn else wanted)
        states.append(env.last_state)
        if info["lives"] < state["lives"]:
            events.append(["died", info["level_display"], info["dots_remaining"], step])
        if info["level"] > state["level"]:
            events.append(["cleared", info["level_display"] - 1, info["lives"], step])
        if over:
            break
    env.close()
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rows = {
        "frames": np.array(frames, dtype=np.uint8),
        "ram": np.array(ram, dtype=np.float32),
        "actions": np.array(actions, dtype=np.int64),
        "scores": np.array(scores, dtype=np.float32),
        "states": np.array([[s[k] for k in keys] for s in states], dtype=np.int64),
        "keys": np.array(keys),
        "downscale": np.array(downscale),
    }
    for name, values in rows.items():
        np.save(folder / f"{name}.npy", values)
    return {
        "seed": seed,
        "steps": len(actions),
        "level": info["level_display"],
        "score": info["score"],
        "lives": info["lives"],
        "events": events,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", required=True, help="first-last")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--game", default="pacman")
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--policy-share", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    first, last = map(int, args.seeds.split("-"))
    work = partial(
        play,
        game=args.game,
        out=args.out,
        max_steps=args.max_steps,
        policy=args.policy,
        policy_share=args.policy_share,
    )
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for done in as_completed([pool.submit(work, seed) for seed in range(first, last + 1)]):
            print(json.dumps(done.result()), flush=True)


if __name__ == "__main__":
    main()
