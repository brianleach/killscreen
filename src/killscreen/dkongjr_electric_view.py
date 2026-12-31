"""What a policy sees on Donkey Kong Jr.'s electric screen: a float vector worked out from one
state and the move the game was last given.

Most of the vine values are what each move is worth by the rules of dkongjr_electric_rules. The
rest shows the sparks: where each is, whether it is active or coming back, which way it goes and
whether it is one of the blue ones that drop between beams. Not on the screen but in the view:
`junior_wait`, `difficulty`, the level (which sets the speed of one spark), and the active state
of a blue spark between leaving the bottom and coming back at the top. The random number is left
out, and so is which gap a blue spark will drop through.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_electric_route import on_electric
from killscreen.dkongjr_electric_rules import SPARKS, open_worths
from killscreen.dkongjr_jungle_view import HELD, _off
from killscreen.dkongjr_rules import DEATH, MOVES, SETTLE
from killscreen.dkongjr_vines import State
from killscreen.features import _part

# The parts of the view, in order, with their number of values. Checkpoints depend on the meaning
# and order of the values, and a net reads only as many as it was trained with: add new ones as a
# part at the end, and older nets still play.
PARTS = (
    ("junior", 12 + len(HELD)),
    ("moves", 3 * len(MOVES) + 1),
    ("sparks", 12 * SPARKS),
)


def electric_feature_count() -> int:
    return sum(width for _, width in PARTS)


class ElectricView:
    """Call `observe` with a state and the move the game was last given. Nothing is kept from one
    call to the next. The view is all zeros while Junior cannot be moved."""

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_electric(state):
            return np.zeros(electric_feature_count(), dtype=np.float32)
        self.state, self.last = state, last
        self.x, self.y = state["junior_x"], state["junior_y"]
        values: list[float] = []
        for part, _ in PARTS:
            values += getattr(self, f"_{part}")()
        return np.array(values, dtype=np.float32)

    def _junior(self) -> list[float]:
        state = self.state
        flags = ("faces_right", "on_vine", "two_vines", "jumping", "falling", "landing")
        return [
            self.x / 255,
            (232 - self.y) / 184,
            *(float(state[f"junior_{flag}"] > 0) for flag in flags),
            state["junior_wait"] / SETTLE,
            state["bonus_left"] / 80,
            state["difficulty"] / 5,
            state["level"] / 21,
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
                values += [1.0, _part(worse, DEATH), _part(worse, 24)]
            else:
                values += [0.0, 1.0, 1.0]
        return [*values, best / 3000]

    def _sparks(self) -> list[float]:
        state = self.state
        values: list[float] = []
        for slot in range(SPARKS):
            active = state[f"release_{slot}_active"]
            away = state[f"release_{slot}_x"] - self.x
            below = state[f"release_{slot}_y"] - self.y
            way = state[f"release_{slot}_dir"]
            down = way in (1, 32)
            values += [
                float(active == 1),
                float(active == 2),
                *_off(away, below),
                float(way == 2),
                float(way == 4),
                float(down),
                float(way == 16),
                float(way == 0),
                float(state[f"release_{slot}_blue"]),
            ]
        return values
