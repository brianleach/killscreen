"""Play games with the look-ahead planner and save them as training examples.

Writes one folder per game for pretrain.py, with the maze view at every step for
Pac-Man; pretrain.py works the Donkey Kong view out from the saved states. A Donkey
Kong game stops once the barrel screen is cleared, as its planner knows no other.
Q*bert has one row for each time he can hop, also without its view, and stops when level 3
starts; rows without any score are the pause after a death, or have no way out.
The saved action is always the planner's, and `scores` holds what each move it settled
between was worth on the steps it planned (NaN elsewhere). With --policy, that
checkpoint plays part of each game while the planner says what it should have done, so
the examples include the places the policy gets itself into. Examples come from the
ROM: keep them out of the repo.

Usage: python scripts/plan_games.py --seeds 80000-80099 --out data/plans/first
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from killscreen.dkong_planner import DkongPlanner
from killscreen.dkong_route import PLAYING
from killscreen.env import KillscreenEnv, resolve_game
from killscreen.planner import Planner
from killscreen.qbert_planner import QbertPlanner
from killscreen.qbert_route import cause_of_death

TURN = 40
QBERT_LEVELS = 2


def load_policy(path: Path, view: str):
    import torch

    from killscreen.ppo import greedy_action, load_checkpoint

    torch.set_num_threads(1)
    model, meta = load_checkpoint(str(path))
    if meta["obs_mode"] != view:
        raise ValueError(f"{path} plays from {meta['obs_mode']}, not the {view} view")
    return partial(greedy_action, model)


def play(
    seed: int, *, game: str, out: Path, max_steps: int, policy: Path | None, policy_share: float
) -> dict:
    dkong = "mario_x" in resolve_game(game).ram
    qbert = "qbert_row" in resolve_game(game).ram
    view = "dkong" if dkong else "qbert" if qbert else "maze"
    act = load_policy(policy, view) if policy else None
    env = KillscreenEnv(game, obs_mode=view, until_ready=qbert)
    planner = QbertPlanner(env) if qbert else (DkongPlanner if dkong else Planner)(env, seed=seed)
    turns = np.random.default_rng([seed, 1])  # not the stream the env draws sticky actions from
    keys = env.game.state_keys()
    seen, actions, scores, events = [], [], [], []
    obs, info = env.reset(seed=seed)
    states = [env.last_state]
    policy_turn = False
    frames, began = 0, time.time()
    for step in range(max_steps):
        state = states[-1]
        if step % TURN == 0:
            policy_turn = act is not None and turns.random() < policy_share
        if qbert:
            live = True  # its planner sees for itself when a death is playing out
        elif dkong:
            live = state["step"] == PLAYING and state["mario_alive"]
        else:
            live = state["level_substate"] == 3 and not state["death_flag"]
        if live:
            wanted = planner.choose(env._last_action)
        else:
            planner.forget()
            wanted = 0
        worth = planner.scores or {}
        scores.append([worth.get(name, np.nan) for name in env.game.action_names()])
        seen.append(obs)
        actions.append(wanted)
        obs, _, over, _, info = env.step(act(obs) if policy_turn else wanted)
        states.append(env.last_state)
        frames += len(env.step_states) * env.frame_skip
        cleared = dkong and states[-1]["screen"] != state["screen"]
        if info["lives"] < state["lives"]:
            left = state["bonus_left"] if dkong else info["dots_remaining"]
            if qbert:
                last = [s for s in (state, *env.step_states) if s["lives"] == state["lives"]][-1]
                left = cause_of_death(last)
            events.append(["died", info["level_display"], left, step])
        if cleared or info["level"] > state["level"]:
            level = state["level"] + env.game.level_offset
            events.append(["cleared", level, info["lives"], step])
        if over or cleared or (qbert and info["level"] >= 4 * QBERT_LEVELS):
            break
    seconds = time.time() - began
    env.close()
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rows = {
        "actions": np.array(actions, dtype=np.int64),
        "scores": np.array(scores, dtype=np.float32),
        "states": np.array([[s[k] for k in keys] for s in states], dtype=np.int64),
        "keys": np.array(keys),
    }
    if view == "maze":
        rows["maze"] = np.array(seen, dtype=np.float32)
    for name, values in rows.items():
        np.save(folder / f"{name}.npy", values)
    return {
        "seed": seed,
        "steps": len(actions),
        "frames": frames,
        "seconds": round(seconds),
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
        games = {pool.submit(work, seed): seed for seed in range(first, last + 1)}
        for done in as_completed(games):
            # A game that fails is named at once; the pool would hide it until all are done.
            failed = done.exception()
            result = {"seed": games[done], "error": repr(failed)} if failed else done.result()
            print(json.dumps(result), flush=True)
    if any(done.exception() for done in games):
        raise SystemExit("some games failed")


if __name__ == "__main__":
    main()
