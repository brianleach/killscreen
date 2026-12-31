"""Donkey Kong Jr.'s electric screen: its floors, what moves on it, and the way to the key.

Junior starts on the bottom platform, climbs the left vines, and crosses the four electric beams
by stretching off a vine and falling onto the next beam. From the top beam he jumps to the key's
vine. Sparks patrol the beams and blue sparks drop between them. The floors are the surfaces
Junior can stand on; x and y are his RAM position and y grows downward.
"""

from __future__ import annotations

from functools import cache

from killscreen.dkongjr_chains_route import CLEARED, FRAME, LOST
from killscreen.dkongjr_start import ELECTRIC
from killscreen.dkongjr_vines import (
    KEY_VINE,
    Floor,
    State,
    Terrain,
    in_play,
    vines_of,
)

# The bottom platform, the four electric beams, and the top beam's walkable middle.
FLOORS = (
    Floor(240, 18, 74),
    Floor(200, 55, 202),
    Floor(160, 55, 202),
    Floor(120, 55, 202),
    Floor(64, 104, 202),
)


def on_electric(state: State) -> bool:
    """Whether Junior can be moved on this screen. With the key in his hand it plays itself."""
    return state["screen"] == ELECTRIC and in_play(state) and not state["junior_has_key"]


@cache
def _terrain(vines: tuple) -> Terrain:
    return Terrain(vines, FLOORS)


def electric(state: State) -> Terrain:
    return _terrain(vines_of(state))


def frames_left(state: State) -> float | None:
    """About the frames left to the key, or None in the air and where no way leads to it."""
    terrain = electric(state)
    place = terrain.place({**state, "junior_falling": 0})
    if place is None:
        return None
    return terrain.frames_to(terrain.on_vine(KEY_VINE)).get(place)


def electric_reward(before: State, state: State) -> tuple[float, bool]:
    """What a step from a state in play earned, and whether it ended the life or the screen."""
    if on_electric(state):
        then, now = frames_left(before), frames_left(state)
        return (0.0 if then is None or now is None else FRAME * (then - now)), False
    cleared = state["junior_has_key"] or state["screen"] != ELECTRIC
    return (CLEARED if cleared else LOST), True
