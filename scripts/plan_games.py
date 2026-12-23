"""Play games with the look-ahead planner and save them as training examples.

Writes one folder per game for pretrain.py, with the maze view at every step for
Pac-Man; pretrain.py works the other views out from the saved states and the action held
at each. A Donkey Kong game stops once level 1 is cleared, as its two planners know no other
screens than the barrels and the rivets. Frogger has one row for each time the frog can hop
and stops when level 4 is cleared. Q*bert has one row for each time he can hop and stops when
level 3 starts; rows without any score are the pause after a death, or have no way out.
The saved action is always the planner's, and `scores` holds what each move it settled
between was worth on the steps it planned (NaN elsewhere). With --policy, that
checkpoint plays part of each game while the planner says what it should have done, so
the examples include the places the policy gets itself into. A checkpoint of the barrel
screen alone leaves the rivets to the planner. Examples come from the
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
from killscreen.dkong_rivet_planner import RivetPlanner
from killscreen.dkong_rivet_route import RIVET_SCREEN, on_rivets
from killscreen.dkong_route import playing
from killscreen.env import KillscreenEnv, resolve_game, view_timing
from killscreen.frogger_planner import FroggerPlanner
from killscreen.frogger_route import cause_of_death as frog_cause
from killscreen.planner import Planner
from killscreen.qbert_planner import QbertPlanner
from killscreen.qbert_route import cause_of_death as qbert_cause

TURN = 40
FROGGER_LEVELS = 4
# Two levels of four rounds; the game counts rounds from 0.
QBERT_ROUNDS = 8


def load_policy(path: Path, views: tuple[str, ...]):
    import torch

    from killscreen.ppo import greedy_action, load_checkpoint

    torch.set_num_threads(1)
    model, meta = load_checkpoint(str(path))
    if meta["obs_mode"] not in views:
        raise ValueError(f"{path} plays from {meta['obs_mode']}, not the {views[0]} view")
    timing = view_timing(meta["obs_mode"])
    if any(meta[key] != value for key, value in timing.items()):
        raise ValueError(f"{path} was trained on other steps than the planner's: {timing}")
    return partial(greedy_action, model), meta["obs_mode"]


def play(
    seed: int, *, game: str, out: Path, max_steps: int, policy: Path | None, policy_share: float
) -> dict:
    ram = resolve_game(game).ram
    dkong, frogger, qbert = (key in ram for key in ("mario_x", "frog_x", "qbert_row"))
    barrels = ("dkong", "dkong_wide")
    joined = tuple(f"{view}+rivets" for view in barrels)
    views = ("maze",)
    if dkong:
        views = (*barrels, *joined)
    elif frogger or qbert:
        views = ("frogger",) if frogger else ("qbert",)
    act, view = load_policy(policy, views) if policy else (None, views[0])
    env = KillscreenEnv(game, obs_mode=view, **view_timing(view))
    kind = DkongPlanner if dkong else FroggerPlanner if frogger else Planner
    planner = QbertPlanner(env) if qbert else kind(env, seed=seed)
    rivet_planner = RivetPlanner(env, seed=seed) if dkong else None
    turns = np.random.default_rng([seed, 1])  # not the stream the env draws sticky actions from
    keys = env.game.state_keys()
    seen, actions, held, scores, events = [], [], [], [], []
    obs, info = env.reset(seed=seed)
    states = [env.last_state]
    policy_turn = False
    frames, began = 0, time.time()
    for step in range(max_steps):
        state = states[-1]
        if step % TURN == 0:
            policy_turn = act is not None and turns.random() < policy_share
        if dkong:
            rivets = state["screen"] == RIVET_SCREEN
            live = on_rivets(state) if rivets else playing(state)
            judge = rivet_planner if rivets else planner
        elif frogger or qbert:
            # A step ends only when the player can hop, and Q*bert's planner sees a death itself.
            rivets, live, judge = False, True, planner
        else:
            rivets = False
            live = state["level_substate"] == 3 and not state["death_flag"]
            judge = planner
        if live:
            wanted = judge.choose(env._last_action)
        else:
            judge.forget()
            wanted = 0
        worth = judge.scores or {}
        scores.append([worth.get(name, np.nan) for name in env.game.action_names()])
        seen.append(obs)
        actions.append(wanted)
        held.append(env._last_action)
        policy_plays = policy_turn and (not rivets or view in joined)
        obs, _, over, _, info = env.step(act(obs) if policy_plays else wanted)
        states.append(env.last_state)
        frames += len(env.step_states) * env.frame_skip
        level_cleared = info["level"] > state["level"]
        if frogger:
            dying = next((s for s in env.step_states if s["dying"]), None)
            if dying:
                events.append(["died", state["level"], frog_cause(dying), step])
        elif info["lives"] < state["lives"]:
            left = state["bonus_left"] if dkong else info["dots_remaining"]
            if qbert:
                last = [s for s in (state, *env.step_states) if s["lives"] == state["lives"]][-1]
                left = qbert_cause(last)
            events.append(["died", info["level_display"], left, step])
        if dkong and state["screen"] == 1 and states[-1]["screen"] != 1:
            events.append(["cleared_barrels", state["level"], info["lives"], step])
        if level_cleared:
            level = state["level"] + env.game.level_offset
            events.append(["cleared", level, info["lives"], step])
        done = (frogger and info["level"] > FROGGER_LEVELS) or (
            qbert and info["level"] >= QBERT_ROUNDS
        )
        if over or done or (dkong and level_cleared):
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
    if view != "maze":
        rows["held"] = np.array(held, dtype=np.int64)
    else:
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
