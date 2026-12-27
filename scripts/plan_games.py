"""Play games with the look-ahead planner and save them as training examples.

Writes one folder per game for pretrain.py, with the maze view at every step for
Pac-Man; pretrain.py works the other views out from the saved states and the action held
at each. A Donkey Kong game stops once level 1 is cleared, which has the barrels and
the rivets. --barrel-level, --elevator-level and --conveyor-level play that one screen of another
level instead and stop when it is over. A Donkey Kong Jr. game stops at the first screen
that has no planner, and only the jungle has one. Frogger has one row for each
time the frog can hop, also without its view, and stops when --stop-after-level is cleared. Q*bert
has one row for each time he can hop and stops when level 4 starts; rows without any score are the
pause after a death, or have no way out.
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

from killscreen.dkong_conveyor_planner import ConveyorPlanner
from killscreen.dkong_conveyor_route import CONVEYOR_SCREEN, on_conveyors
from killscreen.dkong_elevator_planner import ElevatorPlanner
from killscreen.dkong_elevator_route import CLEARED_STEP, ELEVATOR_SCREEN, on_elevators
from killscreen.dkong_planner import DkongPlanner
from killscreen.dkong_rivet_planner import RivetPlanner
from killscreen.dkong_rivet_route import RIVET_SCREEN, on_rivets
from killscreen.dkong_route import playing
from killscreen.dkong_start import BARRELS, start_at
from killscreen.dkongjr_jungle_planner import JunglePlanner
from killscreen.dkongjr_jungle_route import cause_of_death as jungle_death
from killscreen.dkongjr_jungle_route import on_jungle
from killscreen.dkongjr_vines import JUNGLE, died
from killscreen.env import DKONG_JOINED, MAZE_MODES, KillscreenEnv, resolve_game, view_timing
from killscreen.features import BARREL_VIEWS
from killscreen.frogger_ahead import FROGGER_VIEWS
from killscreen.frogger_planner import FroggerPlanner
from killscreen.frogger_route import cause_of_death
from killscreen.pacman_start import FIRST_LEVEL, KILLSCREEN
from killscreen.pacman_start import start_at as pacman_start_at
from killscreen.planner import Planner
from killscreen.qbert_planner import QbertPlanner
from killscreen.qbert_route import lives_lost_to

TURN = 40
SPARE_FROGS = 2  # as many as a game starts with
QBERT_LEVELS = 3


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
    seed: int,
    *,
    game: str,
    out: Path,
    max_steps: int,
    policy: Path | None,
    policy_share: float,
    stop_after_level: int,
    keep_lives: bool,
    barrel_level: int | None,
    elevator_level: int | None,
    conveyor_level: int | None,
    hide_luck: bool,
    maze_view: str,
    start_level: int | None = None,
    boards: int | None = None,
) -> dict:
    game_def = resolve_game(game)
    ram = game_def.ram
    pacman = game_def.mame_set == "pacman"
    if start_level is not None:
        if not pacman:
            raise ValueError("start_level is for Pac-Man only")
        if boards is None:
            boards = 1
        if boards < 1:
            raise ValueError("boards must be >= 1")
    dkong, junior, frogger, qbert = (
        key in ram for key in ("mario_x", "junior_x", "frog_x", "qbert_row")
    )
    barrels = tuple(BARREL_VIEWS)
    if elevator_level:
        barrels = ("elevators",)
    elif conveyor_level:
        barrels = ("conveyors",)
    views = (maze_view,)
    if dkong:
        views = (*barrels, *DKONG_JOINED)
    elif junior:
        views = ("pixels",)
    elif frogger or qbert:
        views = tuple(FROGGER_VIEWS) if frogger else ("qbert",)
    act, view = load_policy(policy, views) if policy else (None, views[0])
    env = KillscreenEnv(game, obs_mode=view, **view_timing(view))
    if dkong:
        planner = DkongPlanner(env, seed=seed, sees_luck=not hide_luck)
        others = {
            RIVET_SCREEN: (RivetPlanner(env, seed=seed, sees_luck=not hide_luck), on_rivets),
            ELEVATOR_SCREEN: (
                ElevatorPlanner(env, seed=seed, sees_luck=not hide_luck),
                on_elevators,
            ),
            CONVEYOR_SCREEN: (
                ConveyorPlanner(env, seed=seed, sees_luck=not hide_luck),
                on_conveyors,
            ),
        }
    elif junior:
        # The planner of each screen, when it can choose, and what a life was lost to there.
        screens = {
            JUNGLE: (
                JunglePlanner(env, seed=seed, sees_luck=not hide_luck),
                on_jungle,
                jungle_death,
            ),
        }
    elif qbert:
        planner = QbertPlanner(env)
    else:
        planner = (FroggerPlanner if frogger else Planner)(env, seed=seed)
    turns = np.random.default_rng([seed, 1])  # not the stream the env draws sticky actions from
    keys = env.game.state_keys()
    seen, actions, held, scores, events = [], [], [], [], []
    obs, info = env.reset(seed=seed)
    if barrel_level:
        obs, info = start_at(env, barrel_level, BARRELS)
    elif elevator_level:
        obs, info = start_at(env, elevator_level, ELEVATOR_SCREEN)
    elif conveyor_level:
        obs, info = start_at(env, conveyor_level, CONVEYOR_SCREEN)
    elif start_level is not None:
        delay = (
            int(env.np_random.integers(0, env.start_delay_max_frames + 1))
            if env.start_delay_max_frames
            else 0
        )
        obs, info = pacman_start_at(env, start_level, delay=delay)
    states = [env.last_state]
    stop_display = start_level + boards - 1 if start_level is not None else None
    policy_turn = False
    frames, began = 0, time.time()
    for step in range(max_steps):
        state = states[-1]
        if step % TURN == 0:
            policy_turn = act is not None and turns.random() < policy_share
        if dkong:
            rivets = state["screen"] == RIVET_SCREEN
            judge, in_play = others.get(state["screen"], (planner, playing))
            live = in_play(state)
        elif junior:
            rivets = False
            judge, in_play, death = screens[state["screen"]]
            live = in_play(state)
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
        policy_plays = policy_turn and (not rivets or view in DKONG_JOINED)
        obs, _, over, _, info = env.step(act(obs) if policy_plays else wanted)
        states.append(env.last_state)
        frames += len(env.step_states) * env.frame_skip
        level_cleared = info["level"] > state["level"]
        if frogger:
            if keep_lives:
                spare = env.game.ram["lives"].read_specs()[0][0]
                env._bridge.write({spare: SPARE_FROGS})
            dying = next((s for s in env.step_states if s["dying"]), None)
            if dying:
                events.append(["died", state["level"], cause_of_death(dying), step])
        elif junior:
            if died(state, states[-1]):
                events.append(["died", state["screen"], death(states[-1]), step])
        elif info["lives"] < state["lives"]:
            left = state["bonus_left"] if dkong else info["dots_remaining"]
            if qbert:
                left = lives_lost_to((state, *env.step_states))[0]
            events.append(["died", info["level_display"], left, step])
        barrels_cleared = dkong and state["screen"] == BARRELS != states[-1]["screen"]
        if barrels_cleared:
            events.append(["cleared_barrels", state["level"], info["lives"], step])
        if junior and state["screen"] == JUNGLE != states[-1]["screen"]:
            events.append(["cleared_jungle", state["level"], info["lives"], step])
        name = "elevators" if elevator_level else "conveyors" if conveyor_level else None
        screen_cleared = name and states[-1]["step"] == CLEARED_STEP
        if screen_cleared:
            events.append([f"cleared_{name}", state["level"], info["lives"], step])
        if level_cleared:
            level = state["level"] + env.game.level_offset
            events.append(["cleared", level, info["lives"], step])
        done = (
            (frogger and info["level"] > stop_after_level)
            or (qbert and info["level"] >= QBERT_LEVELS * env.game.rounds_per_level)
            or (pacman and stop_display is not None and info["level_display"] > stop_display)
        )
        if over or done or (dkong and level_cleared):
            break
        if junior and states[-1]["screen"] not in screens:
            break
        if (barrel_level and barrels_cleared) or screen_cleared:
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
    if dkong or junior or frogger or qbert:
        rows["held"] = np.array(held, dtype=np.int64)
    else:
        rows[view] = np.array(seen, dtype=np.float32)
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
    parser.add_argument(
        "--maze-view",
        default="maze",
        choices=MAZE_MODES,
        help="Pac-Man: the view to record, and the one --policy plays from",
    )
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--policy-share", type=float, default=0.5)
    parser.add_argument(
        "--stop-after-level", type=int, default=4, help="Frogger: end a game once this is cleared"
    )
    parser.add_argument(
        "--start-level",
        type=int,
        help="Pac-Man: start each game on a fresh board of this displayed level (1 to 256)",
    )
    parser.add_argument(
        "--boards",
        type=int,
        help="Pac-Man: stop after this many level clears (default 1 with --start-level)",
    )
    parser.add_argument(
        "--keep-lives",
        action="store_true",
        help="Frogger: give lost frogs back, so that a policy's mistakes do not end the game",
    )
    parser.add_argument("--workers", type=int, default=8)
    alone = parser.add_mutually_exclusive_group()
    alone.add_argument(
        "--barrel-level", type=int, help="Donkey Kong: play this level's first barrel screen alone"
    )
    alone.add_argument(
        "--elevator-level", type=int, help="Donkey Kong: play this level's elevator screen alone"
    )
    alone.add_argument(
        "--conveyor-level", type=int, help="Donkey Kong: play this level's conveyor screen alone"
    )
    parser.add_argument(
        "--hide-luck",
        action="store_true",
        help="Donkey Kong and Donkey Kong Jr.: plan without the game's next random number",
    )
    args = parser.parse_args()
    if args.start_level is not None or args.boards is not None:
        if resolve_game(args.game).mame_set != "pacman":
            parser.error("--start-level and --boards are for Pac-Man only")
        if args.start_level is None:
            args.start_level = FIRST_LEVEL
        if args.boards is None:
            args.boards = 1
        if not FIRST_LEVEL <= args.start_level <= KILLSCREEN:
            parser.error(f"--start-level must be {FIRST_LEVEL} to {KILLSCREEN}")
        if args.boards < 1:
            parser.error("--boards must be >= 1")
    first, last = map(int, args.seeds.split("-"))
    work = partial(
        play,
        game=args.game,
        out=args.out,
        max_steps=args.max_steps,
        policy=args.policy,
        policy_share=args.policy_share,
        stop_after_level=args.stop_after_level,
        keep_lives=args.keep_lives,
        barrel_level=args.barrel_level,
        elevator_level=args.elevator_level,
        conveyor_level=args.conveyor_level,
        hide_luck=args.hide_luck,
        maze_view=args.maze_view,
        start_level=args.start_level,
        boards=args.boards,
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
