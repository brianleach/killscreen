"""The way up Donkey Kong's barrel screen, and a reward for following it."""

from __future__ import annotations

from functools import cache
from typing import Any

import gymnasium as gym
import numpy as np

State = dict[str, int]

# The game's step while Mario can be moved.
PLAYING = 0x0C

# Mario's y while standing on each girder, as (x, y) points, bottom girder first.
GIRDERS = (
    ((48, 240), (112, 240), (203, 235)),
    ((51, 202), (115, 206), (203, 211)),
    ((51, 178), (131, 173), (203, 169)),
    ((51, 136), (131, 141), (203, 145)),
    ((51, 112), (91, 110), (203, 103)),
    ((51, 76), (147, 76), (203, 79)),
)
# x of the full ladders up from each girder. Broken ladders are left out.
LADDERS = ((203,), (51, 115), (131, 203), (51, 91), (203,), (147,))
TOP_Y = 48


def ground(girder: int, x: int) -> float:
    if girder == len(GIRDERS):
        return TOP_Y
    xs, ys = zip(*GIRDERS[girder], strict=True)
    return float(np.interp(x, xs, ys))


def girder_at(x: int, y: int) -> int:
    for girder in reversed(range(len(GIRDERS))):
        if ground(girder, x) >= y - 4:
            return girder
    return 0


def _cost_by(ladder: int, girder: int, x: int) -> float:
    top = ground(girder + 1, ladder)
    return abs(x - ladder) + ground(girder, ladder) - top + route_cost(girder + 1, ladder)


@cache
def best_ladder(girder: int, x: int) -> int:
    return min(LADDERS[girder], key=lambda ladder: _cost_by(ladder, girder, x))


@cache
def route_cost(girder: int, x: int) -> float:
    """Pixels to walk and climb to the top from a spot on a girder."""
    if girder == len(GIRDERS):
        return 0.0
    return _cost_by(best_ladder(girder, x), girder, x)


def distance_left(state: State) -> float:
    x, y = state["mario_x"], state["mario_y"]
    girder = girder_at(x, y)
    if not state["mario_on_ladder"]:
        return route_cost(girder, x)
    ladder = min(LADDERS[girder], key=lambda ladder: abs(ladder - x))
    if abs(ladder - x) > 4:  # a broken ladder: he has to come back down first
        return route_cost(girder, x) + max(0.0, ground(girder, x) - y)
    return max(0.0, y - ground(girder + 1, ladder)) + route_cost(girder + 1, ladder)


def playing(state: State) -> bool:
    return state["step"] == PLAYING and state["mario_alive"] == 1


def screen_reward(before: State, state: State) -> float:
    """What a step on the barrel screen earned: a clear, a lost life, or progress up the route."""
    if state["screen"] != before["screen"]:
        return 10.0
    if state["lives"] < before["lives"]:
        return -5.0
    # Mario's position jumps while he dies and when he comes back.
    if playing(before) and playing(state):
        return (distance_left(before) - distance_left(state)) / 60
    return 0.0


class BarrelScreen(gym.Wrapper):
    """Pays `screen_reward` and ends the episode once the barrel screen is left."""

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        before = self.env.last_state
        obs, _, terminated, truncated, info = self.env.step(action)
        state = self.env.last_state
        over = terminated or state["screen"] != 1
        return obs, screen_reward(before, state), over, truncated, info
