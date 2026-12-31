"""Donkey Kong Jr.: the vines and floors of a screen, and what Junior's moves do on them.

A place is where he can be asked for a move: standing, hanging on one vine, or stretched
between two. `Terrain.moves` lists the whole moves from a place, each with the action to hold,
the place it ends in and the frames it takes, and `Terrain.frames_to` the frames left from every
place to a goal. Deadly falls are left out.

All numbers were measured on MAME 0.289, on the jungle and, for the vines 24 pixels apart, on the
chains. The two side chains there are 19 and 16 pixels from the next one. He lets go
instead of stretching to them, sometimes takes them as he falls, and no more was looked at.
x and y are Junior's RAM position; y grows downward.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from functools import cache, cached_property
from typing import NamedTuple

from killscreen.dkongjr_start import JUNGLE, PLAYING

State = dict[str, int]

DYING = 0x0D
KEY_VINE = 0  # the slot of the vine the key hangs on, but not on the chains

# Frames. A vine move starts only once `junior_wait` has run down, which takes up to 10 more.
WALK = 4 / 3  # a pixel
ABOUT = 4  # to turn round on a floor
# He climbs and slides in jumps of a few pixels: on one vine, then on two.
UP_STEP, UP_FRAMES = (2, 3), (7, 5)
DOWN_STEP, DOWN_FRAMES = 3, (2, 4)
SLIDE = 9  # pixels he slides at most on one vine in a step of the env, 4 frames
TURN = 13  # to the other side of the vine
REACH = 18  # from the side he hangs on to the next vine, or into the air
SWING = 9  # from two vines to one of them, or off
LANDING = 4  # after a jump or a fall, before he can move

REACH_X = 24  # between vines he can hold at once
GRAB_AHEAD, GRAB_BEHIND = 12, 3  # pixels from which he takes a vine
DEADLY = 24  # pixels of a drop
# Height over the start of a jump by frame. He goes a pixel to the side every two frames.
_RISE = (0, 0, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 11, 12, 12, 13, 13, 13, 13, 14)
_FALL = (14, 14, 14, 13, 13, 13, 13, 12, 12, 11, 11, 10, 9, 9, 8, 7, 6, 5, 4, 3, 2, 0)
_BELOW = (-1, -2, -4, -5, -7, -8, -10, -12, -14)
JUMP = _RISE + _FALL + _BELOW
# A let go starts 2 pixels up, and this many frames later he has come down so far.
DROP_FRAMES = {-2: 0, 0: 8, 2: 12, 5: 15, 10: 20, 15: 24, 20: 27, 24: 29}
# He may move three pixels further than asked when an action sticks.
SPILL = 3
STUCK = 0.25  # how often one does
EDGE_COST = 400  # frames


class Vine(NamedTuple):
    x: int
    top: int
    bottom: int


class Floor(NamedTuple):
    """`y` is Junior's while he stands on it, `left` and `right` the last x he can stand at."""

    y: int
    left: int
    right: int


FLOORS = {
    JUNGLE: (
        Floor(232, 12, 74),
        Floor(216, 92, 130),
        Floor(224, 132, 162),
        Floor(216, 164, 202),
        Floor(208, 204, 242),
        Floor(160, 44, 98),
        Floor(112, 44, 82),
        Floor(136, 188, 242),
        Floor(72, 140, 210),
        Floor(64, 12, 154),
    ),
}


@dataclass(frozen=True)  # not tuples: a Stand must not equal a Hang
class Stand:
    floor: int
    x: int
    side: int  # the way he faces; a jump does not turn him


@dataclass(frozen=True)
class Hang:
    """On one vine, with his body on its left (-1) or right (1) side."""

    vine: int
    y: int
    side: int


@dataclass(frozen=True)
class Stretch:
    """An arm out from `vine` to the `side`: on the next vine there, or on nothing."""

    vine: int
    y: int
    side: int


Place = Stand | Hang | Stretch


class Move(NamedTuple):
    action: str
    to: Place
    frames: float


def vines_of(state: State) -> tuple[Vine, ...]:
    slots = (
        Vine(state[f"vine_pos_{i}_x"], state[f"vine_y0_{i}_y"], state[f"vine_y1_{i}_y"])
        for i in range(21)
    )
    return tuple(vine for vine in slots if vine.x)


def in_play(state: State) -> bool:
    return state["step"] == PLAYING and state["junior_alive"] == 1


def died(before: State, after: State) -> bool:
    """Whether the step between two states cost the life. `lives` drops only much later."""
    if not in_play(before):
        return False
    return after["step"] == DYING or (after["step"] == PLAYING and not after["junior_alive"])


def _toward(side: int) -> str:
    return "right" if side > 0 else "left"


class Terrain:
    def __init__(self, vines: tuple[Vine, ...], floors: tuple[Floor, ...]) -> None:
        self.vines, self.floors = vines, floors
        # The highest and lowest y he can hang at.
        self.spans = [(vine.top + 6, vine.bottom + 5) for vine in vines]

    def _blocked(self, x: int, y: int) -> bool:
        """Whether a floor is in the way of his body at x, y."""
        return any(f.left <= x <= f.right and f.y + 4 <= y <= f.y + 23 for f in self.floors)

    def next_vine(self, vine: int, side: int, y: int) -> int | None:
        x = self.vines[vine].x + side * REACH_X
        for i, (other, (high, low)) in enumerate(zip(self.vines, self.spans, strict=True)):
            if other.x == x and high <= y <= low and not self._blocked(x, y):
                return i
        return None

    def _stretch(self, vine: int, y: int, side: int) -> Stretch:
        """Between two vines there is one place, named from the left one."""
        far = self.next_vine(vine, side, y)
        return Stretch(far, y, 1) if side < 0 and far is not None else Stretch(vine, y, side)

    # -- where he is --------------------------------------------------------

    def place(self, state: State) -> Place | None:
        """Junior's place, or None in the air."""
        x, y = state["junior_x"], state["junior_y"]
        if state["junior_on_vine"]:
            for i, (vine, (high, low)) in enumerate(zip(self.vines, self.spans, strict=True)):
                off = x - vine.x
                if abs(off) <= REACH_X // 2 and high - 3 <= y <= low + 3:
                    y = min(max(y, high), low)
                    if off:
                        return self._stretch(i, y, 1 if off > 0 else -1)
                    return Hang(i, y, -1 if state["junior_faces_right"] else 1)
            return None
        if state["junior_jumping"] or state["junior_falling"]:
            return None
        return self.standing(x, y, 1 if state["junior_faces_right"] else -1)

    def standing(self, x: int, y: int, side: int) -> Stand | None:
        for i, floor in enumerate(self.floors):
            if floor.y == y and floor.left <= x <= floor.right:
                return Stand(i, x, side)
        return None

    def position(self, place: Place) -> tuple[int, int]:
        if isinstance(place, Stand):
            return place.x, self.floors[place.floor].y
        x = self.vines[place.vine].x
        return x + (12 * place.side if isinstance(place, Stretch) else 0), place.y

    # -- falls and jumps ----------------------------------------------------

    def drop(self, x: int, y: int, side: int) -> tuple[Stand, float] | None:
        """Where a let go at x, y lands and when, or None if it kills."""
        under = [i for i, f in enumerate(self.floors) if f.left <= x <= f.right and f.y >= y - 2]
        if not under:
            return None
        floor = min(under, key=lambda i: self.floors[i].y)
        # The game counts from a height rounded up to a multiple of 4.
        if self.floors[floor].y - (y & ~3) >= DEADLY:
            return None
        down = self.floors[floor].y - y
        frames = next(f for far, f in DROP_FRAMES.items() if far >= down)
        return Stand(floor, x, side), frames + LANDING

    def grabbed(self, x: int, y: int, side: int) -> int | None:
        """The vine he takes when he is at x, y and faces `side`."""
        for i, (vine, (high, low)) in enumerate(zip(self.vines, self.spans, strict=True)):
            if -GRAB_BEHIND <= side * (vine.x - x) <= GRAB_AHEAD and high <= y <= low:
                return i
        return None

    def jump(self, start: Stand) -> tuple[Place, float] | None:
        """Where a jump the way he faces ends and when, or None if it kills or hits the end of
        a floor."""
        (x0, y0), side = self.position(start), start.side
        for frame in range(3, len(JUMP)):
            x, y = x0 + side * ((frame - 1) // 2), y0 - JUMP[frame]
            vine = self.grabbed(x, y, side)
            if vine is not None:
                return Hang(vine, y, -side), frame
            for i, floor in enumerate(self.floors):
                if not floor.left <= x <= floor.right:
                    continue
                if frame > 21 and y0 - JUMP[frame - 2] < floor.y <= y0 - JUMP[frame - 1]:
                    return Stand(i, x, side), frame + LANDING
                if i != start.floor and floor.y < y < floor.y + 16:
                    return None
        return None

    # -- moves --------------------------------------------------------------

    def places(self) -> Iterable[Place]:
        return self._moves

    def moves(self, place: Place) -> tuple[Move, ...]:
        return self._moves[place]

    @cached_property
    def _moves(self) -> dict[Place, tuple[Move, ...]]:
        places: list[Place] = [
            Stand(i, x, side)
            for i, floor in enumerate(self.floors)
            for x in range(floor.left, floor.right + 1)
            for side in (-1, 1)
        ]
        for i, (high, low) in enumerate(self.spans):
            for y in range(high, low + 1):
                places += [Hang(i, y, side) for side in (-1, 1)]
                places += {self._stretch(i, y, side) for side in (-1, 1)}
        return {place: tuple(self._from(place)) for place in places}

    def _from(self, place: Place) -> Iterator[Move]:
        if isinstance(place, Stand):
            yield from self._from_floor(place)
        elif isinstance(place, Hang):
            yield from self._from_vine(place)
        else:
            yield from self._from_stretch(place)

    def _from_floor(self, place: Stand) -> Iterator[Move]:
        floor = self.floors[place.floor]
        for side in (-1, 1):
            action, x = _toward(side), place.x + side
            vine = self.grabbed(x, floor.y, side)
            if vine is not None:
                yield Move(action, Hang(vine, floor.y, -side), WALK)
            elif floor.left <= x <= floor.right:
                frames = WALK + self._edge_risk(place, side) + ABOUT * (side != place.side)
                yield Move(action, Stand(place.floor, x, side), frames)
            elif fall := self.drop(x, floor.y, side):
                yield Move(action, *fall)
        ends = [
            self.jump(replace(place, x=near))
            for near in range(place.x - SPILL, place.x + SPILL + 1)
            if floor.left <= near <= floor.right
        ]
        if None not in ends:
            yield Move(f"jump_{_toward(place.side)}", *self.jump(place))

    def _edge_risk(self, place: Stand, side: int) -> float:
        """What a pixel toward a deadly end of the floor costs more: a stuck action walks on."""
        floor = self.floors[place.floor]
        end = floor.right if side > 0 else floor.left
        if self.drop(end + side, floor.y, side) or self.grabbed(end + side, floor.y, side):
            return 0.0
        return EDGE_COST * STUCK ** (abs(end - place.x) // SPILL)

    def _from_vine(self, place: Hang) -> Iterator[Move]:
        vine, y, side = place.vine, place.y, place.side
        x, (high, low) = self.vines[vine].x, self.spans[vine]
        # The end of a floor stops him on a vine that hangs just past it, on the way up only.
        if (up := y - UP_STEP[0]) >= high and not self._blocked(x - 1, up):
            yield Move("up", Hang(vine, up, side), UP_FRAMES[0])
        down = y + DOWN_STEP
        # Where the bottom is too high to let go, two steps of the env have to end above it.
        deadly = self.drop(x, low + DOWN_STEP, -side) is None
        if down <= low:
            if not self._blocked(x, down) and not (deadly and y + 2 * SLIDE > low):
                yield Move("down", Hang(vine, down, side), DOWN_FRAMES[0])
        elif fall := self.drop(x, down, -side):
            yield Move("down", *fall)
        yield Move(_toward(-side), Hang(vine, y, -side), TURN)
        yield Move(_toward(side), self._stretch(vine, y, side), REACH)

    def _from_stretch(self, place: Stretch) -> Iterator[Move]:
        vine, y, side = place.vine, place.y, place.side
        far = self.next_vine(vine, side, y)
        yield Move(_toward(-side), Hang(vine, y, side), SWING)
        if far is None:
            if fall := self.drop(self.position(place)[0], y, side):
                yield Move(_toward(side), fall[0], SWING + fall[1])
            return
        yield Move(_toward(side), Hang(far, y, -side), SWING)
        for action, to, frames in (
            ("up", y - UP_STEP[1], UP_FRAMES[1]),
            ("down", y + DOWN_STEP, DOWN_FRAMES[1]),
        ):
            if self.next_vine(vine, side, to) == far and self.next_vine(far, -side, to) == vine:
                yield Move(action, Stretch(vine, to, side), frames)

    # -- ways ---------------------------------------------------------------

    def on_vine(self, vine: int) -> frozenset[Place]:
        """Every place on one vine, as a goal."""
        high, low = self.spans[vine]
        return frozenset(Hang(vine, y, side) for y in range(high, low + 1) for side in (-1, 1))

    @cached_property
    def _into(self) -> tuple[dict[Place, int], list[list[tuple[int, float]]]]:
        """A number for every place, and for each of them the moves that end there."""
        number = {place: i for i, place in enumerate(self._moves)}
        into: list[list[tuple[int, float]]] = [[] for _ in number]
        for place, moves in self._moves.items():
            for move in moves:
                into[number[move.to]].append((number[place], move.frames))
        return number, into

    @cache  # noqa: B019 - one Terrain a screen, kept as long as the program
    def frames_to(self, goals: frozenset[Place]) -> dict[Place, float]:
        """Frames of the shortest way to the nearest goal, for every place that has one."""
        number, into = self._into
        left: dict[int, float] = {}
        heap = [(0.0, number[goal]) for goal in goals]
        while heap:
            frames, at = heapq.heappop(heap)
            if at in left:
                continue
            left[at] = frames
            for before, more in into[at]:
                if before not in left:
                    heapq.heappush(heap, (frames + more, before))
        return {place: left[i] for place, i in number.items() if i in left}

    def follow(self, state: State, left: dict[Place, float], last: str) -> str:
        """The action to hold next on the shortest way. In the air there is none to choose, and
        the game only sees the jump button go down, so it must come up between two jumps."""
        place = self.place(state)
        move = self.best(place, left) if place else None
        if move is None or (move.action.startswith("jump") and last.startswith("jump")):
            return "noop"
        return move.action

    def best(self, place: Place, left: dict[Place, float]) -> Move | None:
        """The first move of the shortest way, given `frames_to`; None at a goal or with no way."""
        ways: Iterable[Move] = (move for move in self.moves(place) if move.to in left)
        best = min(ways, key=lambda move: move.frames + left[move.to], default=None)
        return best if left.get(place, 0.0) > 0 else None
