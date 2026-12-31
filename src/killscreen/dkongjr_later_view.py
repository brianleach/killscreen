"""What a policy sees on Donkey Kong Jr.'s chains from level 2 on: the view of level 1's, of
dkongjr_chains_view, and then what each move is worth by the rules of dkongjr_later_chains.

Not on the screen, but in it or in those worths: the frames until his next move on a chain can start
(`junior_wait`), when the next bird comes (`bonus_timer`, the part of the bonus that is not drawn),
the rows a bird turns at, which its slot fixes, `difficulty`, and whether a snapjaw along the top is
a slow one (its `dir` is 0). The random number is left out, and so is which chain a snapjaw will
take: that counts as odds.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_chains_view import ChainsView, chains_feature_count
from killscreen.dkongjr_jungle_view import FINE
from killscreen.dkongjr_later_chains import (
    DEATH,
    MOVES,
    State,
    later_worths,
    on_later_chains,
)
from killscreen.features import _part

SHOWN = (*MOVES, "jump")
# The parts of the view, in order, with their number of values. Checkpoints depend on the meaning
# and order of the values, and a net reads only as many as it was trained with: add new ones as a
# part at the end, and older nets still play.
PARTS = (("chains", chains_feature_count()), ("moves", 2 + 3 * len(SHOWN) + 1))


def later_feature_count() -> int:
    return sum(width for _, width in PARTS)


class LaterChainsView:
    """Call `observe` with a state and the move the game was last given. Nothing is kept from one
    call to the next. The view is all zeros while Junior cannot be moved, and on level 1."""

    def __init__(self) -> None:
        self.chains = ChainsView()

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_later_chains(state):
            return np.zeros(later_feature_count(), dtype=np.float32)
        moves = np.array(self._moves(state, last), dtype=np.float32)
        return np.concatenate([self.chains.observe(state, last), moves])

    @staticmethod
    def _moves(state: State, last: str) -> list[float]:
        """For each move whether he can make it and how much worse it is than the best, in lives
        and in frames, then what the best is worth."""
        worth = later_worths(state, last)
        best = min(worth.values(), default=0.0)
        values = [state["junior_wait"] / 12, float(state["junior_falling"] > 0)]
        for move in SHOWN:
            if move in worth:
                worse = worth[move] - best
                values += [1.0, _part(worse, DEATH), _part(worse, FINE)]
            else:
                values += [0.0, 1.0, 1.0]
        return [*values, best / 6000]
