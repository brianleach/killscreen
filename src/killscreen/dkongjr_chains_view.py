"""What a policy sees on Donkey Kong Jr.'s chains: a float vector worked out from one state and the
move the game was last given.

Two things in it are not on the screen: the rows a bird will turn at, which its slot fixes, and
`difficulty`, which shows only in how fast the snapjaws go. The random number is left out, and so
is which chain a snapjaw will take: its way ahead is worked out as if it went past them all.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_chains_route import (
    BIRDS,
    CHAIN_X,
    FAR,
    FLOOR_Y,
    KEY_HOME,
    KEY_Y,
    LAST_PLACE,
    LOOK,
    MOVES,
    SNAPJAWS,
    SPARE,
    State,
    first_row,
    frames_left,
    guard,
    keys,
    lowest,
    met_after,
    next_move,
    next_stand,
    on_chains,
    paths,
    place,
    sideways,
    stand_cost,
    stands,
)
from killscreen.features import _part

WAYS = [("noop", 1), ("up", 1), ("down", 1)]
WAYS += [(side, places + 1) for side in ("left", "right") for places in range(FAR)]
BIRDS_SEEN = 4
BIRD_WAYS = (1, 4, 0, 8, 2, 16)
CLOSED = -1.0  # for a way that would let go of the chains
# The parts of the view, in order, with their number of values. Checkpoints depend on the meaning
# and order of the values, and a net reads only as many as it was trained with: add new ones as a
# part at the end, and older nets still play.
PARTS = (
    ("junior", LAST_PLACE + 1 + 4 + len(MOVES) + 2),
    ("keys", 2 * len(CHAIN_X)),
    ("route", LAST_PLACE - 1 + 3 + len(MOVES)),
    ("ways", 2 * len(WAYS)),
    ("snapjaws", 9 * len(SNAPJAWS)),
    ("birds", 12 * BIRDS_SEEN),
)


def chains_feature_count() -> int:
    return sum(width for _, width in PARTS)


class ChainsView:
    """Call `observe` with a state and the move the game was last given. Nothing is kept from one
    call to the next. The view is all zeros while Junior cannot be moved."""

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_chains(state):
            return np.zeros(chains_feature_count(), dtype=np.float32)
        self.state, self.last = state, last
        self.x, self.y = state["junior_x"], state["junior_y"]
        self.at = place(state) if state["junior_on_vine"] else None
        self.heights = keys(state)
        values: list[float] = []
        for part, _ in PARTS:
            values += getattr(self, f"_{part}")()
        return np.array(values, dtype=np.float32)

    def _junior(self) -> list[float]:
        state = self.state
        return [
            *(float(self.at == at) for at in range(LAST_PLACE + 1)),
            float(self.at is not None),
            float(state["junior_jumping"] > 0),
            self.x / 255,
            (FLOOR_Y - self.y) / 144,
            *(float(self.last == move) for move in MOVES),
            state["bonus_left"] / 80,
            state["difficulty"] / 5,
        ]

    def _keys(self) -> list[float]:
        """For each chain whether a key still hangs on it, and how far it is up."""
        values: list[float] = []
        for y in self.heights:
            values += [0.0, 0.0] if y is None else [1.0, (KEY_Y - y) / (KEY_Y - KEY_HOME)]
        return values

    def _route(self) -> list[float]:
        """How much longer the shortest way is by each place than by the best, then that place."""
        state, open_ = self.state, stands(self.heights)
        best, stand = frames_left(state), next_stand(state)
        low = lowest(self.heights, stand)
        assert low is not None
        aside = 0 if self.at is None else stand - self.at
        way = guard(next_move(state, stand, self.last), state)
        return [
            *(
                _part(stand_cost(state, at) - best, 600) if at in open_ else 1.0
                for at in range(1, LAST_PLACE)
            ),
            best / 1500,
            aside / LAST_PLACE,
            (low - self.y) / 128,
            *(float(way == move) for move in MOVES),
        ]

    def _ways(self) -> list[float]:
        """For each way until when no enemy is on him, with SPARE pixels to spare and then none."""
        if self.at is None:
            return [0.0] * (2 * len(WAYS))
        others, sides = paths(self.state), sideways(self.at)
        return [
            met_after(self.state, *way, others, spare) / LOOK
            if way in WAYS[:3] or way in sides
            else CLOSED
            for spare in (SPARE, 0)
            for way in WAYS
        ]

    def _nearest(self, kind: tuple[tuple[str, ...], ...]) -> list[tuple[int, int, int, int]]:
        """The slot of each enemy in play, how far off it is and its way, the nearest first."""
        state = self.state
        found = [
            (slot, state[x] - self.x, state[y] - self.y, state[way])
            for slot, (active, x, y, way) in enumerate(kind)
            if state[active]
        ]
        return sorted(found, key=lambda enemy: abs(enemy[1]) + abs(enemy[2]))

    def _snapjaws(self) -> list[float]:
        values: list[float] = []
        for _, away, below, way in self._nearest(SNAPJAWS):
            values += [1.0, *_off(away, below)]
            values += [float(way == 1), float(way in (0, 2)), float(way == 4), float(way == 8)]
        return values + [0.0] * (9 * len(SNAPJAWS) - len(values))

    def _birds(self) -> list[float]:
        values: list[float] = []
        for slot, away, below, way in self._nearest(BIRDS)[:BIRDS_SEEN]:
            values += [1.0, *_off(away, below), *(float(way == other) for other in BIRD_WAYS)]
            values.append(_part(first_row(self.state, slot) - self.y, 64) if way in (1, 4) else 0.0)
        return values + [0.0] * (12 * BIRDS_SEEN - len(values))


def _off(away: int, below: int) -> list[float]:
    return [_part(far, size) for far in (away, below) for size in (128, 24)]
