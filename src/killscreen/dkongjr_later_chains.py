"""Donkey Kong Jr.'s chains from level 2 on, played by rules.

There eight birds or more sweep the screen without a break and five fast snapjaws come down, so the
plain way of dkongjr_chains_route, which looks a second ahead and rests at the bottom, ends in
the birds' last rows. Here every way over the chains of the next LOOK frames is reckoned backwards,
from the frames left to the end at the end of it, with the odds that an action sticks. The birds
fly fixed courses. Which chain a snapjaw takes is luck and counts as odds; the random number is
not looked at.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from killscreen.dkongjr_chains_route import (
    BIRD_GONE,
    BIRD_LEFT,
    BIRD_REACH,
    BIRD_RIGHT,
    BIRD_TOP,
    BIRDS,
    CHAIN_X,
    CLIMB,
    FLOCK,
    FLOOR_Y,
    JAW_END,
    JAW_REACH,
    JAW_TOP,
    LAST_PLACE,
    LAST_ROW,
    SECOND_ROW,
    SHIFT,
    SLIDE,
    SNAPJAWS,
    WALK,
    Keys,
    State,
    _pushed,
    _rest,
    first_row,
    grabs,
    held,
    jaw_speed,
    keys,
    lowest,
    on_chains,
    place,
)
from killscreen.dkongjr_vines import STUCK

STEP = 4  # frames, as the env's
LOOK = 240  # frames ahead
TIMES = LOOK // STEP + 1
MOVES = ("noop", "left", "right", "up", "down")
NOOP, LEFT, RIGHT, UP, DOWN = range(len(MOVES))
PLACES = LAST_PLACE + 1  # from the outer side of the first chain to that of the last
HIGH, LOW, GRID = 96, 238, 2  # the heights reckoned with, in pixels: the locks stop him at 96
YS = np.arange(HIGH, LOW + 1, GRID)
HOME = 96  # Junior's y at which the keys he pushes are home for certain
AT = np.arange(PLACES)
CHAIN, SIDE = np.divmod(AT, 3)
XS = np.array([CHAIN_X[c] + 12 * (s == 2) for c, s in zip(CHAIN, SIDE, strict=True)])
TWO = SIDE == 2
# Pixels a step, with a hand on one chain and on two.
CLIMBS, SLIDES = (1.0, 2.25), (6.0, 3.0)
# Past a key that hangs at the bottom he slides faster, and he takes the key along to DRAGGED.
HANGS, PAST, FAST, DRAGGED = 205, (-2, 14), 11.0, 226
DRAGS = -9, 9  # around a key's height, where sliding takes it along
# After a move to the side the next move waits 9 to 12 frames, counted while a direction is held.
WAITS = 4  # steps of waiting told apart
SETTLED = ((2, 2 / 3), (3, 1 / 3))

DEATH = 2000.0  # frames a life is worth
AFTER = 2.0  # what a frame of the way left counts beyond LOOK
FALL = 400.0  # frames a let go to the floor costs, where birds come along and no chain is held
SPARE, NEAR = 4, 0.04  # pixels around an enemy's reach, and what a step in them costs, in lives
AIMS = 3  # stands to climb from that are weighed

BIRD_BEGINS = 76
NEXT_BIRD = 100  # frames between two from level 2 on
SEEKER = 2  # by slots from the last: it turns a pixel above Junior's height if it can
SEEKS = 86, 121  # his heights at which it does
NOBODY = 120  # where it turns else
COINS = 0.5  # how often a snapjaw takes a chain it comes to
SLOW = 0.53  # pixels a frame of one that has just come, which takes hardly any
SLOW_COINS = 0.1
JAW_ENDS = 24, 228
ON_CELL = 5  # steps one that comes down is on a Junior who stays


def on_later_chains(state: State) -> bool:
    """Whether Junior can be moved on the chains of a level after the first."""
    return state["level"] > 1 and on_chains(state)


class Track(NamedTuple):
    odds: float
    bird: bool
    way: np.ndarray  # x and y at each step


def _lay(corners: list[tuple[float, float, float]]) -> np.ndarray:
    """x and y at each step, from corners (frame, x, y). Outside them it is not there."""
    frames, x, y = zip(*corners, strict=True)
    looks = np.arange(TIMES) * STEP
    there = (looks >= frames[0]) & (looks <= frames[-1])
    return np.where(there, [np.interp(looks, frames, x), np.interp(looks, frames, y)], -99.0)


def turns_at(state: State, slot: int) -> int:
    """The y at which a bird on its way down on the right turns to fly left."""
    if not seeks(state, slot):
        return first_row(state, slot)
    low, high = SEEKS
    return max(state["junior_y"] - 1, 88) if low <= state["junior_y"] <= high else NOBODY


def seeks(state: State, slot: int) -> bool:
    return flock(state) - slot == SEEKER


def flock(state: State) -> int:
    return FLOCK[min(state["level"], len(FLOCK)) - 1]


def bird_corners(state: State, slot: int, begins: int | None = None) -> list[tuple[int, int, int]]:
    """The corners of a bird's course from now on, or of one that comes in `begins` frames, as
    (frame, x, y)."""
    first = turns_at(state, slot)
    if begins is None:
        frame = 0
        x, y, way = (state[key] for key in BIRDS[slot][1:])
    else:
        frame, x, y, way = begins, BIRD_BEGINS, BIRD_TOP, 1
    if way == 0 and y < 160:
        first = y
    elif way == 2:
        first = y - SECOND_ROW
    elif seeks(state, slot) and (way in (8, 16) or way == 4 and y > first):
        first = NOBODY  # it is past his height, and where it turned does not show
    second = first + SECOND_ROW
    last = y if way == 0 and y >= 160 else second + LAST_ROW[state["level"] > 1]
    course = [(BIRD_RIGHT, BIRD_TOP), (BIRD_RIGHT, first), (BIRD_LEFT, first)]
    course += [(BIRD_LEFT, second), (BIRD_RIGHT, second), (BIRD_RIGHT, last), (BIRD_GONE, last)]
    passed = {1: 0, 4: 1, 0: 2 if y < 160 else 6, 8: 3, 2: 4, 16: 5}[way]
    corners = [(frame, x, y)]
    for to_x, to_y in course[passed:]:
        frame += abs(to_x - x) + abs(to_y - y)
        x, y = to_x, to_y
        corners.append((frame, x, y))
    return corners


def bird_tracks(state: State) -> list[Track]:
    """The courses of the birds, those still to come too."""
    free: dict[int, int] = {}
    tracks = []
    for slot in range(flock(state)):
        free[slot] = 0
        if state[BIRDS[slot][0]]:
            corners = bird_corners(state, slot)
            free[slot] = corners[-1][0]
            tracks.append(Track(1.0, True, _lay(corners)))
    for begins in range(state["bonus_timer"], LOOK, NEXT_BIRD):
        slot = next((slot for slot, frame in free.items() if frame <= begins), None)
        if slot is not None:
            corners = bird_corners(state, slot, begins)
            free[slot] = corners[-1][0]
            tracks.append(Track(1.0, True, _lay(corners)))
    return tracks


def _down(corners: list, frame: float, x: float, y: float, fast: float) -> np.ndarray:
    end = frame + (JAW_END - y) / fast
    top = end + 3 * (JAW_END - JAW_TOP) / fast
    return _lay([*corners, (frame, x, y), (end, x, JAW_END), (top, x, JAW_TOP)])


def _along(
    corners: list, frame: float, x: float, right: bool, odds: float, pace: float, coins: float
) -> list[Track]:
    """The ways of a snapjaw that goes along the top, down each chain it comes to with some odds."""
    tracks = []
    chains = [cx for cx in (CHAIN_X if right else CHAIN_X[::-1]) if (cx > x if right else cx < x)]
    for cx in chains:
        then = frame + abs(cx - x) / pace
        if then >= LOOK or odds < 0.05:
            return tracks
        down = [*corners, (frame, x, JAW_TOP)]
        tracks.append(Track(odds * coins, False, _down(down, then, cx, JAW_TOP, pace)))
        odds *= 1 - coins
        corners, frame, x = down, then, cx
    end = JAW_ENDS[right]
    then = frame + abs(end - x) / pace
    if then < LOOK and odds >= 0.05:
        tracks += _along([*corners, (frame, x, JAW_TOP)], then, end, not right, odds, pace, coins)
    return tracks


def jaw_tracks(state: State) -> list[Track]:
    """The ways the snapjaws may take, with their odds."""
    fast, tracks = jaw_speed(state), []
    for active, jx, jy, jway in SNAPJAWS:
        x, y, way = state[jx], state[jy], state[jway]
        if not state[active] or not x:
            continue
        if way == 4:
            tracks.append(Track(1.0, False, _down([], 0, x, y, fast)))
        elif way == 8:
            top = 3 * (y - JAW_TOP) / fast
            tracks.append(Track(1.0, False, _lay([(0, x, y), (max(top, 1), x, JAW_TOP)])))
            # Up there it goes on to the right.
            tracks += _along([], top, x, True, 1.0, fast, COINS)
        elif way == 0 and y == JAW_TOP:
            tracks += _along([], 0, x, False, 1.0, SLOW, SLOW_COINS)
        elif way == 0:  # it leaps from the cage to the chains' tops
            lands = max(0.0, (88 - x) / fast)
            for right in (False, True):
                tracks += _along([], lands, 88, right, 0.5, fast, COINS)
        else:
            tracks += _along([], 0, x, way == 1, 1.0, fast, COINS)
    return tracks


def _touch(track: Track, spare: int) -> np.ndarray:
    """Whether it is on a Junior at each step, place and height."""
    (behind, before), (above, below) = BIRD_REACH if track.bird else JAW_REACH
    x, y = track.way
    away = x[:, None] - XS
    left = np.where(SIDE == 1, behind, -before) - spare
    right = np.where(SIDE == 0, -behind, before) + spare
    wide = (away >= left) & (away <= right)
    under = y[:, None] - YS
    high = (under >= above - spare) & (under <= below + spare)
    return wide[:, :, None] & high[:, None, :]


def dangers(tracks: list[Track]) -> np.ndarray:
    """The odds that he loses his life at each step, place and height."""
    safe = np.ones((TIMES, PLACES, len(YS)), np.float32)
    for track in tracks:
        odds = track.odds if track.odds == 1 else 1 - (1 - track.odds) ** (1 / ON_CELL)
        safe *= 1 - odds * _touch(track, 0)
        safe *= 1 - NEAR * track.odds * _touch(track, SPARE)
    return 1 - safe


def _left(heights: Keys, stand: int) -> np.ndarray:
    """Frames from every place and height if the keys over `stand` are the next."""
    low = lowest(heights, stand)
    assert low is not None
    shifts = np.abs(AT - stand)[:, None] + 2 * ((AT == stand)[:, None] & (low > YS))
    way = SHIFT * shifts + SLIDE * np.maximum(low - YS, 0)
    return (
        way
        + CLIMB * np.maximum(np.maximum(YS, low) - HOME, 0)
        + _rest(stand, _pushed(heights, stand))
    )


def _aims(heights: Keys) -> list[int]:
    """The places with a hand on each of two chains that have a key to push."""
    return [at for at in range(2, LAST_PLACE, 3) if lowest(heights, at) is not None]


@lru_cache(maxsize=256)
def ends(heights: Keys, stand: int) -> np.ndarray:
    """Frames left at the end of the reckoning, by how far he is with the keys over `stand`: not
    under them yet, pushing them, or done."""
    pushed = tuple(None if c in held(stand) else y for c, y in enumerate(heights))
    under = SHIFT * np.abs(AT - stand)[:, None] + CLIMB * np.maximum(YS - HOME, 0)
    done = [_left(pushed, to) for to in _aims(pushed)] or [np.zeros((PLACES, len(YS)))]
    return np.stack(
        [_left(heights, stand), under + _rest(stand, _pushed(heights, stand)), np.min(done, 0)]
    ).astype(np.float32)


class Slide(NamedTuple):
    """Where a step up or down ends from each place and height, between two cells."""

    cell: np.ndarray
    next: np.ndarray
    part: np.ndarray

    def of(self, values: np.ndarray) -> np.ndarray:
        """The values there. Below the lowest he lets go."""
        ends = np.concatenate([values, values[..., -1:] + FALL], axis=-1)
        ends = ends.reshape(*values.shape[:-2], -1)
        return (1 - self.part) * ends[..., self.cell] + self.part * ends[..., self.next]


def _slide(pixels: np.ndarray) -> Slide:
    """For the pixels he goes down from each place and height."""
    size = len(YS)
    to = np.clip(np.arange(size) + pixels / GRID, 0, size)
    cell = to.astype(int)
    row = (size + 1) * AT[:, None]
    part = (to - cell).astype(np.float32)
    return Slide(row + cell, row + np.minimum(cell + 1, size), part)


UPWARD = _slide(np.where(TWO, -CLIMBS[1], -CLIMBS[0])[:, None] * np.ones(len(YS)))


@lru_cache(maxsize=256)
def downward(heights: Keys) -> tuple[Slide, np.ndarray]:
    """How he slides with the keys at these heights, and what dragging them down costs."""
    pixels = np.where(TWO, SLIDES[1], SLIDES[0])[:, None] * np.ones(len(YS))
    cost = np.zeros((PLACES, len(YS)), np.float32)
    for chain, height in enumerate(heights):
        if height is None:
            continue
        holds = (CHAIN == chain) | (TWO & (CHAIN == chain - 1))
        past = YS - height
        if height >= HANGS:
            fast = holds[:, None] & (past >= PAST[0]) & (past <= PAST[1])
            pixels = np.where(fast, FAST, pixels)
        else:
            along = holds[:, None] & (past >= DRAGS[0]) & (past <= DRAGS[1])
            steps = (DRAGS[1] - DRAGS[0]) / pixels
            cost += along * AFTER * CLIMB * (DRAGGED - height) / steps
    return _slide(pixels), cost


class Reckoning:
    """What each move is worth over the next LOOK frames, pushing the keys over one stand first."""

    def __init__(self, state: State, stand: int, danger: np.ndarray) -> None:
        heights = keys(state)
        self.stand, self.low = stand, lowest(heights, stand)
        self.under = self.low <= YS
        end = ends(heights, stand)
        # A new life begins with all of the way.
        self.lost = DEATH + AFTER * float(end[0].max())
        self.over = not any(y is not None and c not in held(stand) for c, y in enumerate(heights))
        # worth[action given last][how far, wait, place, height]
        worth = np.repeat(AFTER * end[None, :, None], WAITS, 2)
        worth = np.repeat(worth, len(MOVES), 0)
        self.down, self.drag = downward(heights)
        self.first = np.zeros((TIMES, PLACES), np.float32)
        for time in range(TIMES - 1, 0, -1):
            risk = danger[time]
            worth = risk * self.lost + (1 - risk) * worth
            self._pass(worth)
            self.first[time] = worth[NOOP, 0, 0, :, -1]
            values = self._values(worth)
            worth = (1 - STUCK) * values.min(0) + STUCK * values
        self.values = values

    def _pass(self, worth: np.ndarray) -> None:
        """Under the keys he pushes them, and at the top they are home."""
        at = self.stand
        home = YS <= HOME
        worth[:, 1, :, at, home] = worth[:, 2, :, at, home]
        worth[:, 0, :, at, self.under] = worth[:, 1, :, at, self.under]
        if self.over:
            worth[:, 2] = 0.0

    def _values(self, worth: np.ndarray) -> np.ndarray:
        """The worth of each action a step before."""
        values = np.empty_like(worth)
        values[NOOP] = worth[NOOP]
        for action, side in ((LEFT, -1), (RIGHT, 1)):
            end = 0 if side < 0 else -1
            lets_go = np.where(YS >= FLOOR_Y - 18, FALL + worth[NOOP][:, 0, end, -1:], self.lost)
            after = sum(share * worth[action][:, wait] for wait, share in SETTLED)
            moved = np.empty_like(after)
            if side < 0:
                moved[:, 1:], moved[:, 0] = after[:, :-1], lets_go
            else:
                moved[:, :-1], moved[:, -1] = after[:, 1:], lets_go
            values[action][:, 0] = moved
        values[UP][:, 0] = UPWARD.of(worth[UP][:, 0])
        values[DOWN][:, 0] = self.down.of(worth[DOWN][:, 0]) + self.drag
        # Off the stand a climb leaves the keys behind.
        off = AT != self.stand
        values[UP][1, 0, off] = values[UP][0, 0, off]
        for action in (LEFT, RIGHT, UP, DOWN):
            values[action][:, 1:] = worth[action][:, :-1]
        return values + STEP * (1.0 if not self.over else np.array([1, 1, 0])[:, None, None, None])

    def of(self, at: int, y: int, wait: int) -> np.ndarray:
        """The worth of each action from where he is."""
        far = int(at == self.stand and y >= self.low)
        cell = min(max((y - HIGH) / GRID, 0), len(YS) - 1)
        low, part = int(cell), cell % 1
        row = self.values[:, far, min(wait // STEP, WAITS - 1), at]
        return (1 - part) * row[:, low] + part * row[:, min(low + 1, len(YS) - 1)]


def reckonings(state: State) -> list[Reckoning]:
    heights = keys(state)
    danger = dangers(bird_tracks(state) + jaw_tracks(state))
    at = place(state) if state["junior_on_vine"] else 3 * round((state["junior_x"] - 43) / 24)
    y = min(max(state["junior_y"], HIGH), LOW)
    here = min(max(at, 0), PLACES - 1), (y - HIGH) // GRID
    aims = sorted(_aims(heights), key=lambda stand: _left(heights, stand)[here])
    return [Reckoning(state, stand, danger) for stand in aims[:AIMS]]


def chain_worths(state: State) -> dict[str, float]:
    """What each move is worth on the chains, in frames to the end, by the best of the stands."""
    at, y, wait = place(state), state["junior_y"], state["junior_wait"]
    end = min(max(at, 0), LAST_PLACE)
    values = np.min([r.of(end, y, wait) for r in reckonings(state)], axis=0)
    if at == end:
        return dict(zip(MOVES, values.tolist(), strict=True))
    # Past an end chain only a move back leads on, and one more to the outside lets go.
    back, off = ("right", "left") if at < 0 else ("left", "right")
    worths = dict.fromkeys(MOVES, float(values.min()) + SHIFT + STEP)
    worths[back] -= STEP
    worths[off] += FALL if y >= FLOOR_Y - 18 else DEATH
    return worths


def floor_worths(state: State) -> dict[str, float]:
    """What each move is worth on the floor: a jump at a chain now, or a walk to one."""
    x, faces_right = state["junior_x"], state["junior_faces_right"] > 0
    birds = [track.way for track in bird_tracks(state)]
    first = np.min([r.first for r in reckonings(state)], axis=0)
    (behind, before), (above, below) = BIRD_REACH

    def risk(xs: np.ndarray) -> float:
        for way in birds:
            bx, by = way[:, : len(xs)]
            near = (np.abs(bx - xs) <= before + SPARE) & (by - FLOOR_Y >= above - SPARE)
            if (near & (by - FLOOR_Y <= below + SPARE)).any():
                return DEATH
        return 0.0

    worths = {}
    for chain in range(len(CHAIN_X)):
        if grabs(x, faces_right, chain):
            on = first[2, 3 * chain : 3 * chain + 2].min()
            worths["jump"] = float(on + 2 * STEP + risk(np.full(3, x)))
    for side, move in ((-1, "left"), (1, "right")):
        for chain, chain_x in enumerate(CHAIN_X):
            far = side * (chain_x - x) - 8
            if far <= 0:
                continue
            steps = int(far * WALK / STEP) + 1
            if steps + 3 >= TIMES:
                continue
            on = first[steps + 2, 3 * chain : 3 * chain + 2].min()
            walk = risk(x + side * np.minimum(np.arange(steps + 3) * STEP / WALK, far))
            worth = float(on + (steps + 2) * STEP + walk)
            worths[move] = min(worths.get(move, np.inf), worth)
    worths["noop"] = 2 * STEP + min(worths.values())
    return worths


JUNIOR = ("x", "y", "wait", "on_vine", "faces_right", "jumping", "falling")
FIELDS = ("level", "difficulty", "bonus_timer")
FIELDS += tuple(f"junior_{part}" for part in JUNIOR) + tuple(f"block_{i}_y" for i in range(6))
FIELDS += tuple(key for kind in (SNAPJAWS, BIRDS) for part in kind for key in part)


@lru_cache(maxsize=1)
def _worths(values: tuple[int, ...]) -> dict[str, float]:
    state = dict(zip(FIELDS, values, strict=True))
    if state["junior_on_vine"]:
        return chain_worths(state)
    if state["junior_jumping"] or state["junior_falling"]:
        return {}
    return floor_worths(state)


def later_worths(state: State, last: str) -> dict[str, float]:
    """Frames to the end, a life lost counted with all of the way again, by the best way that begins
    with each move. Empty in the air, where nothing can be chosen."""
    worths = dict(_worths(tuple(state[field] for field in FIELDS)))
    if last.startswith("jump") and "jump" in worths:
        # The game jumps only when the button goes down, so it has to come up first.
        worths["noop"] = min(worths["noop"], worths.pop("jump"))
    return worths


def later_way(state: State, last: str) -> str:
    """The move for a Junior on the chains of level 2 or later, given the move played last."""
    worths = later_worths(state, last)
    return min(worths, key=worths.get, default="noop")
