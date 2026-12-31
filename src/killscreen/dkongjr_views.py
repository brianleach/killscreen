"""Donkey Kong Jr.'s views, one for each screen a net can play, and what training needs of them.

A new screen is one more line at the end of JR_SCREENS: nets joined before keep their turns. Joined
with "+", in the order they have there, the views make a Dict with whose `turn` it is, as Donkey
Kong's do.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations
from typing import NamedTuple, Protocol

import numpy as np
from gymnasium import spaces

from killscreen.dkongjr_chains_route import State, chains_reward, on_chains
from killscreen.dkongjr_chains_view import ChainsView, chains_feature_count
from killscreen.dkongjr_electric_route import electric_reward, on_electric
from killscreen.dkongjr_electric_view import ElectricView, electric_feature_count
from killscreen.dkongjr_jungle_route import jungle_reward, on_jungle
from killscreen.dkongjr_jungle_view import JungleView, jungle_feature_count
from killscreen.dkongjr_later_chains import on_later_chains
from killscreen.dkongjr_later_view import LaterChainsView, later_feature_count
from killscreen.dkongjr_spring_route import (
    on_springboard_later,
    on_springboard_level2,
    spring_reward,
)
from killscreen.dkongjr_spring_view import SpringView, spring_feature_count


class View(Protocol):
    def observe(self, state: State, last: str) -> np.ndarray: ...


class JrScreen(NamedTuple):
    view: Callable[[], View]  # all zeros while Junior cannot be moved on its screen
    size: int
    in_play: Callable[[State], bool]
    # What a step from a state in play earned, and whether it ended the life or the screen.
    reward: Callable[[State, State], tuple[float, bool]]


JR_SCREENS = {
    "jr_jungle": JrScreen(JungleView, jungle_feature_count(), on_jungle, jungle_reward),
    "jr_chains": JrScreen(ChainsView, chains_feature_count(), on_chains, chains_reward),
    "jr_springboard": JrScreen(
        SpringView, spring_feature_count(), on_springboard_level2, spring_reward
    ),
    # The chains from level 2 on, which without it stay with the net of jr_chains.
    "jr_later_chains": JrScreen(
        LaterChainsView, later_feature_count(), on_later_chains, chains_reward
    ),
    "jr_electric": JrScreen(ElectricView, electric_feature_count(), on_electric, electric_reward),
    "jr_springboard_later": JrScreen(
        SpringView, spring_feature_count(), on_springboard_later, spring_reward
    ),
}


def joined_modes(names: list[str]) -> tuple[str, ...]:
    """The obs_modes for some views: each alone, and two or more of them in the order given."""
    return tuple("+".join(some) for n in range(len(names)) for some in combinations(names, n + 1))


JR_MODES = joined_modes(list(JR_SCREENS))


class JrViews:
    """The views of one obs_mode of JR_MODES."""

    def __init__(self, obs_mode: str) -> None:
        self.views = {name: JR_SCREENS[name].view() for name in obs_mode.split("+")}

    def space(self) -> spaces.Box | spaces.Dict:
        boxes = {
            name: spaces.Box(-np.inf, np.inf, (JR_SCREENS[name].size,), np.float32)
            for name in self.views
        }
        if len(boxes) == 1:
            return next(iter(boxes.values()))
        return spaces.Dict(boxes | {"turn": spaces.Box(0, len(boxes), (1,), np.float32)})

    def observe(self, state: State, last: str) -> np.ndarray | dict[str, np.ndarray]:
        """Alone a view is its vector. The turn is the net's whose screen Junior can be moved on,
        counted from 1, and 0 while he cannot be moved or no net is there for the screen. Where two
        could play, it is the last one's."""
        seen = {name: view.observe(state, last) for name, view in self.views.items()}
        if len(seen) == 1:
            return next(iter(seen.values()))
        in_play = [JR_SCREENS[name].in_play(state) for name in seen]
        turn = max(i * playing for i, playing in enumerate(in_play, 1))
        return seen | {"turn": np.array([turn], dtype=np.float32)}
