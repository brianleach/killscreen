"""Play a few scripted players under a training reward, before training on it.

Give it the options of the train_ppo.py run: it plays the same envs, one at a time, and ignores
what only the learner or the gate uses. It fails if standing still or acting at random earns at
least as much, discounted, as heading for the goal.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/check_reward.py \
      --game dkong --obs-mode dkong --barrel-screen --games 10

With --life-loss-ends-return the discounted return ends at the first lost life, as in the
learner. For an episode that --near-deaths cuts short the learner adds what its critic expects
of the rest, and this does not. With --near-deaths nothing is judged: no player here heads for
staying alive.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np
from train_ppo import training_env, training_parser

from killscreen.dkong_conveyor_forecast import Rules
from killscreen.dkong_conveyor_route import CONVEYOR_SCREEN
from killscreen.dkong_elevator_route import ELEVATOR_SCREEN
from killscreen.dkong_elevator_route import plain_walk as elevator_walk
from killscreen.dkong_planner import walk
from killscreen.dkong_rivet_route import RIVET_SCREEN
from killscreen.dkong_rivet_route import plain_walk as rivet_walk
from killscreen.dkong_route import playing
from killscreen.env import KillscreenEnv, resolve_game, view_timing
from killscreen.frogger_planner import FroggerPlanner
from killscreen.maze import Maze
from killscreen.qbert_planner import QbertPlanner
from killscreen.text import tile_position
from killscreen.vec import make_env

Player = Callable[[], int]
# How near a barrel is jumped: the first plan that the barrel planner tries.
REACH = 26


def dkong_way(env: KillscreenEnv) -> Player:
    names = env.game.action_names()
    rules, before = Rules(), None

    def choose() -> int:
        nonlocal rules, before
        state, last = env.last_state, names[env._last_action]
        if not playing(state):
            rules, before = Rules(), None
            return 0
        if state["screen"] == CONVEYOR_SCREEN:
            move = rules.choose(state, last)
        elif state["screen"] == ELEVATOR_SCREEN:
            move = elevator_walk(state, before, last)
        elif state["screen"] == RIVET_SCREEN:
            move = rivet_walk(state, before, last)
        else:
            move = walk(state, before, REACH)
        before = state
        return names.index(move)

    return choose


def nearest_dot(env: KillscreenEnv) -> Player:
    names, held = env.game.action_names(), "noop"

    def choose() -> int:
        nonlocal held
        state, maze = env.last_state, Maze(env.game, env.last_vram)
        here = tile_position(env.game, state["pacman_x"], state["pacman_y"])
        left = maze.distances(maze.dots)
        # On a dot, or where the maze has no tile, he keeps going.
        if left.get(here):
            held = min(maze.next[here], key=lambda move: left[maze.next[here][move]])
        return names.index(held)

    return choose


def way_to_goal(env: KillscreenEnv) -> Player | None:
    """The plain way of this game, or None where there is none."""
    ram = env.game.ram
    if "mario_x" in ram:
        return dkong_way(env)
    if "pacman_x" in ram:
        return nearest_dot(env)
    timing = {"frame_skip": env.frame_skip, "until_ready": env.until_ready}
    planner = None
    if "frog_x" in ram and timing == view_timing("frogger"):
        planner = FroggerPlanner(env)
    if "qbert_row" in ram and timing == view_timing("qbert"):
        planner = QbertPlanner(env)
    return planner and (lambda: planner.choose(env._last_action))


def play(args: argparse.Namespace, new_player: Callable[[KillscreenEnv], Player | None]) -> dict:
    """The means of one player over --games episodes, or {} if this setup has no such player."""
    # The tilemap changes neither the game nor the reward, and the way to the dots needs it.
    vram = resolve_game(args.game).text is not None
    env = make_env(**({"game": args.game, "include_vram": vram} | training_env(args)))
    rows = []
    try:
        for game in range(args.games):
            # Seeded once, as in training: a seed also chooses a whole game over a saved start.
            _, info = env.reset(seed=None if game else args.seed)
            player = new_player(env.unwrapped)
            if player is None:
                return {}
            total = discounted = 0.0
            steps, over, counts = 0, False, True
            while not over and steps < args.max_steps:
                lives = info["lives"]
                _, reward, terminated, truncated, info = env.step(player())
                total += reward
                discounted += counts * reward * args.gamma**steps
                if args.life_loss_ends_return and info["lives"] < lives:
                    counts = False
                steps += 1
                over = terminated or truncated
            rows.append((total, discounted, steps, not (over and terminated)))
    finally:
        env.close()
    totals, discounts, lengths, cut = zip(*rows, strict=True)
    return {
        "return": np.mean(totals),
        "discounted": np.mean(discounts),
        "steps": np.mean(lengths),
        "cut": sum(cut),
    }


def main() -> None:
    parser = training_parser()
    parser.description = "Play scripted players under the reward of a train_ppo.py run."
    parser.add_argument("--games", type=int, default=10, help="episodes for each player")
    parser.add_argument("--max-steps", type=int, default=3000, help="cut an episode after these")
    args = parser.parse_args()

    actions = len(resolve_game(args.game).actions)
    rng = np.random.default_rng(args.seed)
    players = {
        "stands still": lambda env: lambda: 0,
        "acts at random": lambda env: lambda: int(rng.integers(actions)),
        "heads for the goal": way_to_goal,
    }
    if args.near_deaths is not None:
        # That reward pays mostly for staying alive, and the way to the nearest dot runs into the
        # ghosts: at 0.5 it earned -2.23 over 40 episodes, standing still -2.00.
        del players["heads for the goal"]
    print(f"{args.games} episodes each, gamma {args.gamma}")
    print(f"{'player':<20}{'return':>10}{'discounted':>12}{'steps':>8}{'cut short':>11}")
    found = {}
    for name, new_player in players.items():
        if means := play(args, new_player):
            found[name] = means["discounted"]
            print(
                f"{name:<20}{means['return']:>10.2f}{means['discounted']:>12.3f}"
                f"{means['steps']:>8.0f}{means['cut']:>11}",
                flush=True,
            )
    goal = found.pop("heads for the goal", None)
    if goal is None:
        print("no plain way to the goal exists for this setup: nothing was checked")
        return
    if beat := [name for name, value in found.items() if value >= goal]:
        raise SystemExit(f"bad reward: a player who {' or '.join(beat)} earns as much or more")
    print("heading for the goal earns the most")


if __name__ == "__main__":
    main()
