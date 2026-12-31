"""What a policy sees on Donkey Kong Jr.'s jungle: a float vector worked out from one state and the
move the game was last given.

Most of it is what each move is worth by the rules of dkongjr_jungle_rules. Not on the screen, but
in it or in those worths: the frames until his next move on a vine can start (`junior_wait`);
`difficulty`; and whether a snapjaw going left is a slow one (its `dir` is 0, not 2). The last two
show only in how fast they go. Where a snapjaw turns and when Mario lets the next one go are odds
measured in recorded games. The random number is left out, and so is which way a snapjaw will turn.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_jungle_route import SNAPJAWS, on_jungle
from killscreen.dkongjr_jungle_rules import open_worths
from killscreen.dkongjr_rules import DEATH, MOVES, SETTLE
from killscreen.dkongjr_vines import State
from killscreen.features import _part

HELD = (*MOVES, "jump")
WAYS = (0, 2), (1,), (4,), (8,)  # of a red snapjaw: left, right, down, up
SEEN = 4  # snapjaws of each kind
FINE = 30  # frames worse than the best that still show apart from more
# The parts of the view, in order, with their number of values. Checkpoints depend on the meaning
# and order of the values, and a net reads only as many as it was trained with: add new ones as a
# part at the end, and older nets still play.
PARTS = (
    ("junior", 10 + len(HELD)),
    ("moves", 3 * len(MOVES) + 1),
    ("red", (5 + len(WAYS)) * SEEN),
    ("marios", 5 * SEEN),
)


def jungle_feature_count() -> int:
    return sum(width for _, width in PARTS)


class JungleView:
    """Call `observe` with a state and the move the game was last given. Nothing is kept from one
    call to the next. The view is all zeros while Junior cannot be moved."""

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_jungle(state):
            return np.zeros(jungle_feature_count(), dtype=np.float32)
        self.state, self.last = state, last
        self.x, self.y = state["junior_x"], state["junior_y"]
        values: list[float] = []
        for part, _ in PARTS:
            values += getattr(self, f"_{part}")()
        return np.array(values, dtype=np.float32)

    def _junior(self) -> list[float]:
        state = self.state
        flags = ("faces_right", "on_vine", "two_vines", "jumping", "falling")
        return [
            self.x / 255,
            (232 - self.y) / 184,
            *(float(state[f"junior_{flag}"] > 0) for flag in flags),
            state["junior_wait"] / SETTLE,
            state["bonus_left"] / 80,
            state["difficulty"] / 5,
            *(float(self.last == move) for move in HELD),
        ]

    def _moves(self) -> list[float]:
        """For each move whether he can make it and how much worse it is than the best, in lives
        and in frames, then what the best is worth."""
        worth = open_worths(self.state, self.last)
        best = min(worth.values(), default=0.0)
        values: list[float] = []
        for move in MOVES:
            if move in worth:
                worse = worth[move] - best
                values += [1.0, _part(worse, DEATH), _part(worse, FINE)]
            else:
                values += [0.0, 1.0, 1.0]
        return [*values, best / 3000]

    def _nearest(self, slots: range) -> list[tuple[int, int, int]]:
        """The slot of each snapjaw in play and how far off it is, the nearest first."""
        found = [
            (slot, self.state[x] - self.x, self.state[y] - self.y)
            for slot, (active, x, y) in enumerate(SNAPJAWS)
            if slot in slots and self.state[active] and self.state[x]
        ]
        return sorted(found, key=lambda jaw: abs(jaw[1]) + abs(jaw[2]))[:SEEN]

    def _red(self) -> list[float]:
        values: list[float] = []
        for slot, away, below in self._nearest(range(5)):
            way = self.state[f"snapjaw_{slot}_dir"]
            values += [1.0, *_off(away, below), *(float(way in ways) for ways in WAYS)]
        return values + [0.0] * ((5 + len(WAYS)) * SEEN - len(values))

    def _marios(self) -> list[float]:
        values: list[float] = []
        for _, away, below in self._nearest(range(5, len(SNAPJAWS))):
            values += [1.0, *_off(away, below)]
        return values + [0.0] * (5 * SEEN - len(values))


def _off(away: int, below: int) -> list[float]:
    return [_part(far, size) for far in (away, below) for size in (128, 24)]
