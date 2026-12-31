"""Play Donkey Kong Jr.'s springboard screen by rules.

Up to the first vine he waits for a moment from which the courses of the platform and the ropes
take him on. From there on the rules of dkongjr_rules weigh every way over the vines and the top
floor against the birds and their eggs, which follow fixed courses too.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_rules import LOOK, SLICE, TIMES, Forecast, Rules
from killscreen.dkongjr_spring_route import (
    EDGE,
    FLOORS,
    PILLAR,
    PLATFORM_Y,
    START,
    Course,
    course,
    jump_ends,
    on_first_rope,
    springboard,
    throw_ends,
)
from killscreen.dkongjr_vines import JUMP, State

# Birds fly a pixel a frame: right along the top from Mario's hand, down past the end of the top
# floor and left along a row that their slot decides.
BIRDS = 5
HAND_X, FLIGHT_Y, TURN_X, GONE_X = 76, 66, 174, 7
FIRST, LAST = 88, 120  # the highest row and the lowest
# The rows by slot, with odds. At the first row the game compares the slot with a register that
# holds what the code for Junior's own move left there, so there they are odds of his moves.
ROWS = (
    ((0.5, FIRST), (0.5, 104)),
    ((0.1, FIRST), (0.9, LAST)),
    ((1, 112),),
    ((1, LAST),),
    ((1, LAST),),
)
SEEKER = 3  # this one turns a pixel above Junior's height if he is between the rows then,
CLOSE = 40  # and for so many frames after it he has no time to get out of its row
NEXT_BIRD = 100  # frames between two
LAYERS = (1, 3)  # slots whose bird lets go of an egg where it turns
EGG_X, EGG_GONE = 182, 202
EGG_FROM = 67  # but not with Junior above this

# How far a bird's and an egg's middle is from Junior's when they touch: left, right, up and down,
# by where his body is. From the game's code, and tried by putting one next to him. The pixels more
# are for what they move between two looks.
BIRD_REACH = np.array([(11, 11, 7, 7), (8, 17, 8, 7), (18, 18, 9, 9), (17, 8, 8, 7)])
CLOSE_REACH = BIRD_REACH + (0, 0, LAST - FIRST, LAST - FIRST)
EGG_REACH = np.array([(9, 9, 11, 11), (6, 15, 12, 11), (16, 16, 13, 13), (15, 6, 12, 11)])


def rows_of(slot: int, y: int, junior_y: int) -> list[tuple[float, int]]:
    """The odds of each row for a bird that is at y on its way down."""
    if slot == SEEKER and FIRST - 2 <= junior_y <= LAST + 1:
        return [(1.0, max(min(max(junior_y - 1, FIRST), LAST), y))]
    # Whatever has not turned before turns at the last.
    open_rows = [(odds, row) for odds, row in ROWS[slot] if row >= y] or [(1, LAST)]
    total = sum(odds for odds, _ in open_rows)
    return [(odds / total, row) for odds, row in open_rows]


def _lay(corners: list[tuple[float, float, float]]) -> np.ndarray:
    """x and y at each look, from corners (frame, x, y). Outside them it is not there."""
    frames, x, y = zip(*corners, strict=True)
    looks = np.arange(TIMES) * SLICE
    there = (looks >= frames[0]) & (looks <= frames[-1])
    return np.stack([np.interp(looks, frames, x), np.interp(looks, frames, y)]) * there


class Ways:
    """The ways of all birds and eggs of the next LOOK frames, as they are found."""

    def __init__(self, junior_y: int) -> None:
        self.junior_y = junior_y
        self.odds: list[float] = []
        self.reach: list[np.ndarray] = []
        self.tracks: list[np.ndarray] = []

    def add(self, odds: float, reach: np.ndarray, corners: list[tuple[int, int, int]]) -> None:
        if corners[0][0] < LOOK:
            self.odds.append(odds)
            self.reach.append(reach)
            self.tracks.append(_lay(corners))

    def egg(self, odds: float, begins: int, y: int) -> None:
        self.add(odds, EGG_REACH, [(begins, EGG_X, y), (begins + EGG_GONE - y, EGG_X, EGG_GONE)])

    def bird(self, slot: int, x: int, y: int, begins: int) -> int:
        """Adds one that is at x, y in `begins` frames, and returns when it is gone."""
        if x < TURN_X and y > FLIGHT_Y + 2:  # on its row
            gone = begins + x - GONE_X
            self.add(1.0, BIRD_REACH, [(begins, x, y), (gone, GONE_X, y)])
            return gone
        over = begins + TURN_X - x  # at the end of the top floor
        for odds, row in rows_of(slot, y, self.junior_y):
            turns = over + row - y
            gone = turns + TURN_X - GONE_X
            self.add(
                odds,
                BIRD_REACH,
                [(begins, x, y), (over, TURN_X, y), (turns, TURN_X, row), (gone, GONE_X, row)],
            )
            if slot == SEEKER and FIRST - 2 <= self.junior_y <= LAST + 1 and turns > begins:
                corners = [(turns, TURN_X, row), (turns + CLOSE, TURN_X - CLOSE, row)]
                self.add(odds, CLOSE_REACH, corners)
            if slot in LAYERS and self.junior_y >= EGG_FROM:
                self.egg(odds, turns, row)
        return gone


def forecast(state: State) -> Forecast:
    """The ways of the birds and eggs, those still to come too."""
    ways, free = Ways(state["junior_y"]), dict.fromkeys(range(BIRDS), 0)
    for slot in range(BIRDS):
        if state[f"bird_{slot}_egg"]:
            ways.egg(1.0, 0, min(state[f"bird_{slot}_egg_y"], EGG_GONE - 1))
        if state[f"bird_{slot}_active"]:
            free[slot] = ways.bird(slot, state[f"bird_{slot}_x"], state[f"bird_{slot}_y"], 0)
    for begins in range(state["bonus_timer"], LOOK, NEXT_BIRD):
        slot = next(slot for slot, frame in free.items() if frame <= begins)
        free[slot] = ways.bird(slot, HAND_X, FLIGHT_Y, begins)
    return (
        np.array(ways.odds),
        np.array(ways.reach).reshape(-1, 4, 4),
        np.array(ways.tracks).reshape(-1, 2, TIMES),
    )


VINE_RULES = Rules(
    springboard,
    forecast,
    (
        "bonus_timer",
        *(
            f"bird_{slot}_{part}"
            for slot in range(BIRDS)
            for part in ("active", "x", "y", "egg", "egg_y")
        ),
    ),
)

READY = 39, 49  # where he jumps from on the start floor
BACK = 86, 95  # and on the pillar, to get back there
TURN = 6  # pixels to spare from the end of that before he turns round
FAR_AHEAD = 480  # frames a course is followed
LETS_GO = 64  # the first rope is left of this when he lets go of it to catch the vine
SAFE_Y = 176  # high enough on that rope
SPOTS = range(-4, 3)  # from the platform's middle, where he may wait on it


def clear_of_platform(x: int, ahead: Course) -> bool:
    """Whether a jump to the left from the pillar passes the platform, which kills from below."""
    return not any(
        FLOORS[PILLAR].y - rise <= PLATFORM_Y + 23
        and abs(x - (frame - 1) // 2 - ahead.platform[frame]) <= EDGE + 2
        for frame, rise in enumerate(JUMP[1:], 2)
    )


def spot_to_wait(off: int, ahead: Course) -> int | None:
    """How far from the platform's middle he waits, if he is `off` from it now: where a jump first
    catches the first rope, and the nearest of those."""
    for begins in range(0, FAR_AHEAD - 60, 4):
        spots = [
            spot
            for spot in SPOTS
            if abs(spot - off) <= begins
            and jump_ends(ahead.platform[begins] + spot, ahead, begins) == "rope"
        ]
        if spots:
            return min(spots, key=lambda spot: abs(spot - off))
    return None


def lets_go(ahead: Course) -> bool:
    """Whether a Junior who lets go of the first rope now catches the vine over the ledge."""
    return max(ahead.rope[12:45]) <= LETS_GO


def lands_on_platform(x: int, y: int, ahead: Course) -> bool:
    """Whether a Junior who slides off the second rope now comes down on the platform."""
    frame = 17 + max(0, 190 - y)
    lands = x + ahead.rope[frame] - ahead.rope[0]
    return all(abs(lands - ahead.platform[frame + fall]) <= 8 for fall in (8, 16, 24))


def _toward(x: int, low: int, high: int) -> str | None:
    return "right" if x < low else "left" if x > high else None


def _on_floor(x: int, right: bool, last: str, ahead: Course) -> str:
    """The move on the start floor or the pillar."""
    on_start = x <= FLOORS[START].right
    low, high = READY if on_start else BACK
    facing = right == on_start
    # Turning round takes a few pixels, and more when the game repeats the step.
    if on_start and not facing:
        high -= TURN
    elif not facing:
        low += TURN
    if move := _toward(x, low, high):
        return move
    if not facing:
        return "right" if on_start else "left"
    # From standing, as a step that repeats a walk would take him off the floor.
    if last != "noop":
        return "noop"
    if on_start:
        return "jump_right" if throw_ends(x, ahead, 0) else "noop"
    return "jump_left" if clear_of_platform(x, ahead) else "noop"


def _on_platform(x: int, right: bool, last: str, ahead: Course) -> str:
    if not right and last == "noop" and jump_ends(x, ahead, 0) == "rope":
        return "jump_left"
    off = x - ahead.platform[0]
    spot = spot_to_wait(off, ahead)
    if spot is None:
        return "noop"
    if off - spot > 1 or (right and off - spot > -2):
        return "left"
    return "right" if spot - off > 1 else "noop"


def _below(state: State, last: str) -> str | None:
    """The move on the way to the first vine, or None on the vines and the floors they lead to."""
    x, y = state["junior_x"], state["junior_y"]
    if state["junior_on_spring"]:
        # It throws him up only if the button goes down while he is on it.
        return "noop" if last.startswith("jump") else "jump"
    if state["junior_on_vine"] and not state["junior_on_rope"]:  # on a rope the game says both
        return None
    ahead = course(state, FAR_AHEAD)
    if state["junior_on_rope"]:
        if not on_first_rope(state):
            return "down" if lands_on_platform(x, y, ahead) else "noop"
        if lets_go(ahead):
            return "left"
        return "up" if y > SAFE_Y else "noop"
    if state["junior_jumping"] or state["junior_landing"]:
        return "noop"
    right = state["junior_faces_right"] > 0
    if state["junior_on_platform"]:
        return _on_platform(x, right, last, ahead)
    if y == FLOORS[START].y and x <= FLOORS[PILLAR].right:
        return _on_floor(x, right, last, ahead)
    return None


def spring_way(state: State, last: str) -> str:
    move = _below(state, last)
    return VINE_RULES.way(state, last) if move is None else move
