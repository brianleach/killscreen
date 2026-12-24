"""Where the fireballs of Donkey Kong's rivet screen can be over the next 96 frames, and which
of the things Mario could do meanwhile would run into one.

The rules were read off the game's RAM frame by frame, over 136 lives on MAME 0.289. A
fireball walks right (way 1) or left (way 2) at half a pixel a frame, or left more slowly
(way 0), and turns back at gaps and floor ends. Every 86 frames it picks way 0 or way 1, even
odds. On ways 1 and 2 it takes one in four of the ladders it passes, but goes down one only
if Mario is on a lower floor. It never turns on a ladder, and leaves it on way 0.

Those are the speeds at difficulty 1. The game moves the fireballs on 4 of 8 frames there, on 5
at difficulty 2, 6 at 3 and 4, and 7 at 5 (code at $30FA), and `pace` is how much faster that
is. From difficulty 3 on, the second and the fourth fireball are now and then marked to take
every ladder and to stand still at the top for 255 moves if Mario is no higher ($31DD, $32D6).
Standing shows, the mark does not, so the odds here leave the mark out.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from killscreen.dkong_rivet_route import (
    DOWN_COST,
    FLOOR_X,
    FLOOR_Y,
    KONG,
    LADDERS,
    RIVET_BIT,
    RIVET_X,
    STEP_COST,
    UP_COST,
    floor_at,
    ladder_floors,
    rivet_mask,
)
from killscreen.dkong_route import State

HORIZON = 96
TIMES = np.arange(2, HORIZON + 1, 2)

LEFT_SLOW, RIGHT, LEFT, DOWN, UP = 0, 1, 2, 4, 8
SPEED = {LEFT_SLOW: -0.375, RIGHT: 0.5, LEFT: -0.5}  # pixels a frame
CLIMBING = {UP: -1 / 6, DOWN: 0.5}
PICK_EVERY = 86
MOVES_OF_8 = (4, 4, 5, 6, 6, 7)  # by difficulty
TAKES_LADDER = 0.25
# Where fireballs turn back, on each floor and at a gap from its left and its right.
FIRE_X = ((16, 239), (24, 231), (32, 223), (40, 215), (48, 207))
GAP_LEFT, GAP_RIGHT = 4, 5
# A fireball kills within so many pixels of Mario. Its y is about a pixel above the floor.
REACH_X, REACH_Y, BOB = 8, 7, 1

JUMP_FRAMES, LANDING = 42, 4
# Mario's height over the floor at each frame of a jump.
JUMP_RISE = np.array(
    [0, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 11, 12, 12, 13, 13, 13, 13, 14, 14, 14]
    + [14, 13, 13, 13, 13, 12, 12, 11, 11, 10, 9, 9, 8, 7, 6, 5, 4, 3, 2, 0]
)
JUMP_SPEED = 0.5

# What Mario could do from here, and then stand still. The steps go 24 pixels, the walks as far
# as the floor and the time allow, and the climbs take the nearest ladder to the other floor.
PLANS = ("stand", "step_left", "step_right", "walk_left", "walk_right")
PLANS += ("jump", "jump_left", "jump_right", "up", "down")

Point = tuple[float, float, float]  # frame, x, y


class Fireball(NamedTuple):
    x: int
    base: int  # its y without the bobbing
    way: int
    wait: int  # its own moves until it picks a way again: twice as many frames at difficulty 1
    end: int  # 8 more than the y at the end of the ladder it is on
    frozen: int  # its own moves for which it still stands at a ladder top


class Paths(NamedTuple):
    odds: np.ndarray  # (paths,)
    x: np.ndarray  # (paths, TIMES)
    y: np.ndarray


def pace(difficulty: int) -> float:
    """How much faster fireballs are than at difficulty 1."""
    return MOVES_OF_8[min(difficulty, 5)] / MOVES_OF_8[1]


def _at_times(points: list[Point], times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames, xs, ys = zip(*points, strict=True)
    return np.interp(times, frames, xs), np.interp(times, frames, ys)


def open_gaps(mask: int, floor: int) -> list[int]:
    return [x for x in RIVET_X if floor and not mask >> RIVET_BIT[floor, x] & 1]


@lru_cache(maxsize=100_000)
def fireball_paths(fire: Fireball, mask: int, mario_floor: int, pace: float) -> Paths:
    """Every way the fireball can go, with its odds. Works in frames of difficulty 1, of which
    `pace` go by in each real one."""
    horizon = HORIZON * pace
    found: list[tuple[float, list[Point]]] = []

    def walk(odds: float, points: list[Point], floor: int, way: int, pick: float) -> None:
        now, x, y = points[-1]
        speed = SPEED[way]
        low, high = FIRE_X[floor]
        for gap in open_gaps(mask, floor):
            if x < gap:
                high = min(high, gap - GAP_LEFT)
            else:
                low = max(low, gap + GAP_RIGHT)
        turn = now + max(0.0, (high - x if speed > 0 else x - low) / abs(speed))
        until = min(turn, pick, horizon)
        if way != LEFT_SLOW:
            ladders = [(at, UP) for at in LADDERS[floor]]
            if mario_floor < floor:
                ladders += [(at, DOWN) for at in LADDERS[floor - 1]]
            ahead = [((at - x) / speed, at, to) for at, to in ladders if (at - x) / speed > 0]
            if ahead and now + min(ahead)[0] < until:
                away, at, to = min(ahead)
                here = [*points, (now + away, at, y)]
                to_floor = floor + (1 if to == UP else -1)
                climb(odds * TAKES_LADDER, here, FLOOR_Y[to_floor], to, pick)
                # A little past the ladder, so as not to meet it again.
                walk(odds * (1 - TAKES_LADDER), [*here, _past(here[-1], speed)], floor, way, pick)
                return
        points = [*points, (until, x + speed * (until - now), y)]
        if until >= horizon:
            found.append((odds, points))
        elif until == pick:
            for picked in (LEFT_SLOW, RIGHT):
                walk(odds / 2, points, floor, picked, pick + PICK_EVERY)
        else:
            walk(odds, points, floor, LEFT if way == RIGHT else RIGHT, pick)

    def climb(odds: float, points: list[Point], end_y: float, way: int, pick: float) -> None:
        now, x, y = points[-1]
        there = now + max(0.0, (end_y - y) / CLIMBING[way])
        points = [*points, (there, x, end_y)]
        if there >= horizon:
            found.append((odds, points))
        else:
            # The count to its next pick stands still on a ladder.
            walk(odds, points, floor_at(int(end_y)), LEFT_SLOW, pick + there - now)

    start = [(0.0, float(fire.x), float(fire.base))]
    pick = 2.0 * fire.wait
    if fire.way in CLIMBING:
        climb(1.0, start, fire.end - 8, fire.way, pick)
    elif fire.frozen:
        thaw = 2.0 * fire.frozen
        start.append((min(thaw, horizon), float(fire.x), float(fire.base)))
        walk(1.0, start, floor_at(fire.base), LEFT_SLOW, thaw + pick)
    else:
        walk(1.0, start, floor_at(fire.base), fire.way if fire.way in SPEED else LEFT_SLOW, pick)
    places = [_at_times(points, TIMES * pace) for _, points in found]
    return Paths(
        np.array([odds for odds, _ in found]),
        np.array([x for x, _ in places]),
        np.array([y for _, y in places]),
    )


def _past(point: Point, speed: float) -> Point:
    frame, x, y = point
    return frame + 0.1, x + 0.1 * speed, y


def stretch(floor: int, x: float, mask: int) -> tuple[int, int]:
    """The ends of the piece of floor Mario can walk on without a jump."""
    low, high = FLOOR_X[floor]
    for gap in open_gaps(mask, floor):
        if x < gap:
            high = min(high, gap - 1)
        else:
            low = max(low, gap + 1)
    if floor == len(FLOOR_Y) - 1:
        if x < sum(KONG) / 2:
            high = min(high, KONG[0])
        else:
            low = max(low, KONG[1])
    return low, high


def _jump(frame: float, x: float, y: float, side: int, flown: int = 0) -> list[Point]:
    """A jump to a side (-1, 0 or 1), or the rest of one that has `flown` so many frames."""
    ground = y + JUMP_RISE[flown]
    return [
        (frame + i - flown, x + side * JUMP_SPEED * (i - flown), ground - JUMP_RISE[i])
        for i in range(flown, JUMP_FRAMES)
    ]


def mario_paths(state: State) -> tuple[np.ndarray, np.ndarray]:
    """Mario's (x, y) at each of TIMES for every one of PLANS. In the air each begins with the
    rest of the jump, and on a ladder all but the climbs hold on to it."""
    x, y, mask = float(state["mario_x"]), float(state["mario_y"]), rivet_mask(state)
    before: list[Point] = [(0.0, x, y)]
    if state["mario_on_ladder"]:
        low, high = ladder_floors(state["mario_y"])
        climbs = {
            "up": (UP_COST * (y - FLOOR_Y[high]), x, float(FLOOR_Y[high])),
            "down": (DOWN_COST * (FLOOR_Y[low] - y), x, float(FLOOR_Y[low])),
        }
        places = [_at_times([*before, climbs[p]] if p in climbs else before, TIMES) for p in PLANS]
        return np.array([a for a, _ in places]), np.array([b for _, b in places])
    if state["mario_jumping"] and state["mario_jump_frames"] < JUMP_FRAMES:
        speed = state["mario_jump_dx"]
        side = 0 if not speed else -1 if speed >= 0x8000 else 1
        before = _jump(0.0, x, y, side, state["mario_jump_frames"])
        frame, x, _ = before[-1]
        before.append((frame + LANDING, x, before[-1][2]))
    start, x, y = before[-1]
    floor = floor_at(int(y))
    y = float(FLOOR_Y[floor])
    low, high = stretch(floor, x, mask)

    def walked(to: float, frame: float = start) -> Point:
        to = min(max(to, low), high)
        return frame + STEP_COST * abs(to - x), to, y

    def climb(ladders: tuple[int, ...], to: int, cost: float) -> list[Point]:
        near = [at for at in ladders if low <= at <= high]
        if not near:
            return []
        foot = walked(min(near, key=lambda at: abs(at - x)))
        return [foot, (foot[0] + cost * abs(FLOOR_Y[to] - y), foot[1], float(FLOOR_Y[to]))]

    then: dict[str, list[Point]] = {
        "stand": [],
        "step_left": [walked(x - 24)],
        "step_right": [walked(x + 24)],
        "walk_left": [walked(low)],
        "walk_right": [walked(high)],
        "jump": _jump(start, x, y, 0),
        "jump_left": _jump(start, x, y, -1),
        "jump_right": _jump(start, x, y, 1),
        "up": climb(LADDERS[floor], floor + 1, UP_COST),
        "down": climb(LADDERS[floor - 1], floor - 1, DOWN_COST) if floor else [],
    }
    places = [_at_times(before + then[plan], TIMES) for plan in PLANS]
    return np.array([a for a, _ in places]), np.array([b for _, b in places])


class Forecast(NamedTuple):
    soon: np.ndarray  # (PLANS,) odds that a fireball gets him within 48 frames
    late: np.ndarray  # within 96
    first: np.ndarray  # the first frame one could get him, HORIZON if none can
    standing: list[tuple[float, float]]  # each fireball's odds and first frame if he stands


def forecast(state: State, fires: list[Fireball], pace: float) -> Forecast:
    x, y = mario_paths(state)
    mario_floor = floor_at(state["mario_y"])
    mask = rivet_mask(state)
    escape_soon, escape_late = np.ones(len(PLANS)), np.ones(len(PLANS))
    first = np.full(len(PLANS), float(HORIZON))
    standing = []
    for fire in fires:
        paths = fireball_paths(fire, mask, mario_floor, pace)
        hit = (np.abs(paths.x[None] - x[:, None]) <= REACH_X) & (
            np.abs(paths.y[None] - BOB - y[:, None]) <= REACH_Y
        )
        when = np.where(hit.any(axis=2), TIMES[hit.argmax(axis=2)], 2 * HORIZON)
        soon = ((when <= HORIZON // 2) * paths.odds).sum(axis=1)
        late = ((when <= HORIZON) * paths.odds).sum(axis=1)
        escape_soon *= 1 - soon
        escape_late *= 1 - late
        reached = np.minimum(when.min(axis=1), HORIZON)
        first = np.minimum(first, reached)
        standing.append((float(late[0]), float(reached[0])))
    return Forecast(1 - escape_soon, 1 - escape_late, first, standing)
