"""Donkey Kong Jr.'s jungle: the way to the key over the whole moves of killscreen.dkongjr_vines,
a plain way that plays by it alone, and the rules that keep every other move from killing.
"""

from __future__ import annotations

from functools import cache

from killscreen.dkongjr_chains_route import CLEARED, FRAME, LOST
from killscreen.dkongjr_vines import (
    EDGE_COST,
    FLOORS,
    JUNGLE,
    KEY_VINE,
    STUCK,
    Hang,
    Place,
    Stand,
    State,
    Terrain,
    Vine,
    in_play,
    vines_of,
)

SNAPJAWS = tuple(
    tuple(f"{name}_{i}_{part}" for part in ("active", "x", "y"))
    for name, count in (("snapjaw", 5), ("release", 10))
    for i in range(count)
)
# Pixels between his middle and a snapjaw's that touch, about: sideways, and up or down.
HIT_X, HIT_Y = 16, 8


@cache
def _terrain(vines: tuple[Vine, ...]) -> Terrain:
    return Terrain(vines, FLOORS[JUNGLE])


def jungle(state: State) -> Terrain:
    return _terrain(vines_of(state))


def on_jungle(state: State) -> bool:
    """Whether Junior can be moved in the jungle. With the key in his hand the rest plays itself."""
    return state["screen"] == JUNGLE and in_play(state) and not state["junior_has_key"]


def snapjaws(state: State) -> list[tuple[int, int]]:
    return [(state[x], state[y]) for active, x, y in SNAPJAWS if state[active]]


def cause_of_death(state: State) -> str:
    """What a life was lost to, from the first state in which he is dead."""
    if state["junior_y"] > max(floor.y for floor in FLOORS[JUNGLE]):
        return "water"
    if state["junior_fell_too_far"]:
        return "fall"
    return "time" if state["timeout"] else "snapjaw"


def frames_left(terrain: Terrain, place: Place) -> float:
    return terrain.frames_to(terrain.on_vine(KEY_VINE))[place]


def plain_way(terrain: Terrain, state: State, last: str, reach: int) -> str:
    """The next move of the shortest way to the key. With `reach` he does not climb or cross to
    a snapjaw that close, and jumps the ones that come along his floor."""
    move = terrain.follow(state, terrain.frames_to(terrain.on_vine(KEY_VINE)), last)
    place = terrain.place(state)
    if not reach or place is None:
        return move
    x, y = terrain.position(place)
    ahead = {"left": -24, "right": 24}.get(move, 0)
    for jaw_x, jaw_y in snapjaws(state):
        if isinstance(place, Stand):
            if abs(jaw_y - y) <= HIT_Y and abs(jaw_x - x) <= reach:
                toward = "jump_right" if jaw_x >= x else "jump_left"
                return guard(terrain, toward, state, last)
        elif abs(jaw_x - x - ahead) <= HIT_X and abs(jaw_y - y) <= reach:
            above = jaw_y < y
            if ahead or move == ("up" if above else "down"):
                return "noop"
    return move


def guard(terrain: Terrain, move: str, state: State, last: str) -> str:
    """`move`, or what is left of it when it would kill or do nothing."""
    place = terrain.place(state)
    if place is None or (move.startswith("jump") and last.startswith("jump")):
        return "noop"
    if move == "jump" and isinstance(place, Stand):
        return move
    offered = {each.action: each.frames for each in terrain.moves(place)}
    if move not in offered and move.startswith("jump_"):
        # He has to turn round first, or is where a jump could end in the water.
        side = move.removeprefix("jump_")
        move = (
            side if isinstance(place, Stand) and (place.side > 0) != (side == "right") else "noop"
        )
    # Two stuck actions from a deadly end.
    if offered.get(move, EDGE_COST) >= EDGE_COST * STUCK:
        return "noop"
    return move


def goals(terrain: Terrain) -> list[frozenset[Place]]:
    """Places to go to first, all over the screen but on the key's vine and its twin."""
    found: list[frozenset[Place]] = []
    for i, (high, low) in enumerate(terrain.spans[2:], 2):
        for y in range(high, low - 4, 24):
            found.append(frozenset(Hang(i, y + d, side) for d in range(4) for side in (-1, 1)))
    for i, floor in enumerate(terrain.floors):
        for x in range(floor.left + 10, floor.right - 8, 24):
            found.append(frozenset(Stand(i, x + d, side) for d in range(4) for side in (-1, 1)))
    return found


def jungle_reward(before: State, state: State) -> tuple[float, bool]:
    """What a step from a state in play earned, and whether it ended the life or the screen. In the
    air no way is known, and nothing is paid."""
    if on_jungle(state):
        terrain = jungle(state)
        left = terrain.frames_to(terrain.on_vine(KEY_VINE))
        then, now = (left.get(terrain.place(s)) for s in (before, state))
        return (0.0 if then is None or now is None else FRAME * (then - now)), False
    cleared = state["junior_has_key"] or state["screen"] != JUNGLE
    return (CLEARED if cleared else LOST), True
