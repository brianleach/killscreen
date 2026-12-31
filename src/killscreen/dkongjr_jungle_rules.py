"""Play Donkey Kong Jr.'s jungle by the rules of dkongjr_rules, against the odds of where its
snapjaws may go.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_jungle_forecast import forecast
from killscreen.dkongjr_jungle_route import jungle
from killscreen.dkongjr_rules import Forecast, Rules
from killscreen.dkongjr_vines import State

# How far a snapjaw's middle is from Junior's when they touch: left, right, up and down, by where
# his body is. Measured by putting one next to him. The pixel more is for what they move between
# two looks. The first four are a red one's, the others one of Mario's.
UP, DOWN = 8, 7
REACH = np.array(
    [
        [(9, 9, UP, DOWN), (4, 13, UP, DOWN), (14, 14, UP, DOWN), (13, 4, UP, DOWN)],
        [(12, 12, UP, DOWN), (7, 17, UP, DOWN), (17, 17, UP, DOWN), (17, 7, UP, DOWN)],
    ]
)


def _ahead(state: State) -> Forecast:
    weights, marios, tracks = forecast(state)
    return weights, REACH[marios.astype(int)], tracks


JUNGLE_RULES = Rules(
    jungle,
    _ahead,
    (
        "difficulty",
        *(f"snapjaw_{i}_{part}" for i in range(5) for part in ("active", "x", "y", "dir")),
        *(f"release_{i}_{part}" for i in range(10) for part in ("active", "x", "y")),
    ),
)
FIELDS = JUNGLE_RULES.fields
worths, open_worths, rules_way = JUNGLE_RULES.worths, JUNGLE_RULES.open_worths, JUNGLE_RULES.way
