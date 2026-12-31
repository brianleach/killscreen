"""Donkey Kong Jr.'s springboard screen: its floors, what moves on it, and how Junior flies.

From the start floor he jumps on the springboard. With the button pressed anew while it is down it
throws him up to a small platform or to the second rope, and from the platform he can jump to the
first rope. That one takes him to the left, where he lets go and catches the vine over the ledge.
Vines lead from there to the right, up to the top floor and left to the key.

Nothing here is luck. The platforms, the ropes and the birds follow fixed courses, which were read
in the game's code and checked on MAME 0.289. All of it is for level 2: from level 3 on the
platforms and ropes have other ends to turn at. x and y are Junior's RAM position; y grows downward.
"""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

from killscreen.dkongjr_chains_route import CLEARED, FRAME, LOST
from killscreen.dkongjr_start import SPRINGBOARD
from killscreen.dkongjr_vines import (
    JUMP,
    KEY_VINE,
    Floor,
    Stand,
    State,
    Terrain,
    Vine,
    in_play,
    vines_of,
)

START, PILLAR = 0, 1  # floors the vines do not lead from
FLOORS = (
    Floor(224, 18, 50),
    Floor(224, 84, 130),
    Floor(184, 18, 58),
    Floor(64, 180, 210),
    Floor(64, 82, 170),  # Mario stands at its left end
    Floor(184, 172, 210),
    Floor(104, 18, 42),
)

PLATFORM_Y = 196  # Junior's on the small platform
PLATFORM = 1  # its slot in the block records; the ropes hang from slots 3 and 4
# Level 2's platform and first rope go from these ends to the other and back. From level 4 on
# the springboard has shorter ends.
PLATFORM_ENDS, ROPE_ENDS = (96, 128), (58, 106)
LATER_PLATFORM_ENDS, LATER_ROPE_ENDS = (111, 122), (64, 99)
ROPE_GAP = 48  # from the first rope to the second
ROPE_HIGH, ROPE_LOW, SECOND_ROPE_Y = 165, 170, 179
MOVE_FRAMES = 4  # a pixel of a platform or a rope
PHASE_FRAMES, SWAY_FRAMES = 64, 8

EDGE = 12  # pixels from the platform's middle at which he still stands on it
ROPE_X, ROPE_Y = 6, 4  # pixels off at which he catches a rope with his hands,
HAND_X, HAND_Y = 8, 8  # which are so far ahead of him and above him

# The springboard throws a Junior who jumped at x to x + 26, y 229, this many frames after the jump
# began. Then he rises by so many pixels, frame by frame, and goes a pixel to the right every two.
THROW_FRAME, THROW_X, THROW_Y = 68, 26, 229
THROW = (0, 3, 5, 7, 9, 11, 13, 14, 16, 18, 20, 21, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 35)
THROW += (36, 36, 37, 38, 38, 39, 39, 39, 39, 40, 40, 40, 40, 40, 40, 39, 39, 39, 39, 38, 38, 37)
THROW += (36, 36, 35, 34, 33, 32, 31, 30)


def on_springboard(state: State) -> bool:
    """Whether Junior can be moved on this screen. With the key in his hand it plays itself."""
    return state["screen"] == SPRINGBOARD and in_play(state) and not state["junior_has_key"]


def on_springboard_level2(state: State) -> bool:
    return state["level"] == 2 and on_springboard(state)


def on_springboard_later(state: State) -> bool:
    return state["level"] != 2 and on_springboard(state)


@cache
def _terrain(vines: tuple[Vine, ...], later: bool) -> Terrain:
    terrain = Terrain(vines, FLOORS)
    if later:
        # In the air he takes hits as though he hung on both sides of a vine, and the bottom
        # five pixels below a vine are not a place he can climb back from.
        terrain.fall_body = 2
        terrain.spans = [(high, low - 2) for high, low in terrain.spans]
    return terrain


def springboard(state: State) -> Terrain:
    return _terrain(vines_of(state), state["level"] != 2)


class Course(NamedTuple):
    """Where the small platform and the ropes are, frame by frame from now on."""

    platform: list[int]
    rope: list[int]
    rope_y: list[int]

    def second_rope(self, frame: int) -> int:
        return self.rope[frame] + ROPE_GAP


def _slide(
    state: State, slot: int, ends: tuple[int, int], frames: int, shift: int = 0
) -> list[int]:
    low, high = ends
    x, tick = state[f"block_{slot}_x"], state[f"block_{slot}_tick"]
    there = high - low
    # How far it is on its way there and back. The ropes begin a little before it.
    done = x - low if state[f"block_{slot}_way"] == 1 else 2 * there - (x - low)
    way = (done + (tick + frame + shift) // MOVE_FRAMES for frame in range(frames))
    return [low + (now if now < 0 else there - abs(there - now % (2 * there))) for now in way]


def course(state: State, frames: int) -> Course:
    if state["level"] == 2:
        platform_ends, rope_ends, shift = PLATFORM_ENDS, ROPE_ENDS, 0
    else:
        platform_ends, rope_ends, shift = LATER_PLATFORM_ENDS, LATER_ROPE_ENDS, -1
    y, count, phase = state["rope_0_y"], state["rope_0_count"], state["rope_0_phase"]
    heights = [y]
    for _ in range(frames - 1):
        count += 1
        if count == PHASE_FRAMES:
            count, phase = 0, (phase + 1) % 4
        if count % SWAY_FRAMES == 0:
            if phase == 1 and y != ROPE_HIGH:
                y -= 1
            elif phase == 3 and y != ROPE_LOW:
                y += 1
        heights.append(y)
    return Course(
        _slide(state, PLATFORM, platform_ends, frames, shift),
        _slide(state, 3, rope_ends, frames, shift),
        heights,
    )


def _catches(x: int, y: int, side: int, rope_x: int, rope_y: int) -> bool:
    return abs(x + side * HAND_X - rope_x) <= ROPE_X and abs(y - HAND_Y - rope_y) <= ROPE_Y


def throw_ends(x: int, ahead: Course, begins: int) -> str | None:
    """What a Junior who jumps from x on the start floor in `begins` frames is thrown to: "rope",
    the second, "platform", or None for the pillar below."""
    for frame, rise in enumerate(THROW, THROW_FRAME):
        now_x, now_y = x + THROW_X + (frame - THROW_FRAME) // 2, THROW_Y - rise
        if _catches(now_x, now_y, 1, ahead.second_rope(begins + frame), SECOND_ROPE_Y):
            return "rope"
    off = abs(now_x - ahead.platform[begins + frame])
    return "platform" if off < EDGE else None


def jump_ends(x: int, ahead: Course, begins: int) -> str | None:
    """What a jump to the left from x on the platform in `begins` frames ends on: "rope", the first,
    "platform", or None for all that is no use or kills."""
    for frame, rise in enumerate(JUMP[1:], 2):
        now_x, now_y = x - (frame - 1) // 2, PLATFORM_Y - rise
        at = begins + frame
        if _catches(now_x, now_y, -1, ahead.rope[at], ahead.rope_y[at]):
            return "rope"
        if _catches(now_x, now_y, -1, ahead.second_rope(at), SECOND_ROPE_Y):
            return None
        if rise <= -3:
            return "platform" if abs(now_x - ahead.platform[at]) < EDGE else None
    return None


# About how many frames he still needs from each part of the way before the vines.
FROM_START, FROM_PILLAR, FROM_PLATFORM, FROM_SECOND_ROPE, FROM_ROPE = 1500, 1700, 1200, 1250, 1000


def on_first_rope(state: State) -> bool:
    return abs(state["junior_x"] - state["rope_0_x"]) < ROPE_GAP // 2


def frames_left(state: State) -> float | None:
    """About the frames left to the key, or None in the air and where no way leads to it."""
    if state["junior_on_rope"]:
        return FROM_ROPE if on_first_rope(state) else FROM_SECOND_ROPE
    if state["junior_on_platform"]:
        return FROM_PLATFORM
    terrain = springboard(state)
    place = terrain.place({**state, "junior_falling": 0})
    if isinstance(place, Stand) and place.floor in (START, PILLAR):
        return FROM_START if place.floor == START else FROM_PILLAR
    return terrain.frames_to(terrain.on_vine(KEY_VINE)).get(place)


def spring_reward(before: State, state: State) -> tuple[float, bool]:
    """What a step from a state in play earned, and whether it ended the life or the screen."""
    if on_springboard(state):
        then, now = frames_left(before), frames_left(state)
        return (0.0 if then is None or now is None else FRAME * (then - now)), False
    cleared = state["junior_has_key"] or state["screen"] != SPRINGBOARD
    return (CLEARED if cleared else LOST), True
