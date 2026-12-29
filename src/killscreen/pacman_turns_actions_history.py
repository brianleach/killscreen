"""The maze_turns_actions view with a short action-history window appended.

The first `turns_actions_feature_count` values are the same as `maze_turns_actions`.
After them come `HISTORY` previous steps, newest first. Each step block has 18 values:
5 one-hot requested action, 5 one-hot played action, 5 one-hot desired direction,
1 sticky-override flag, 1 requested-action-changed flag and 1 played-action-changed flag.
Actions and directions share the 0..4 order: noop/none, up, down, left, right.
Missing history slots are zeros. The changed flags compare the step with the one before it,
using noop (0) as the value before the first step. New values go only at the end, so a
checkpoint trained on a shorter view can read the first values it was trained on.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from killscreen.game import GameDef
from killscreen.pacman_turns_actions import (
    ACTIONS,
    DESIRED,
    OVERRIDE,
    TurnsActionsView,
    turns_actions_feature_count,
)

# Number of previous steps in the window.
HISTORY = 6
CHANGED = 2
# Values in one step block.
STEP_FEATURES = ACTIONS + ACTIONS + DESIRED + OVERRIDE + CHANGED


class ActionStep(NamedTuple):
    requested: int
    played: int
    desired: int
    override: int
    requested_changed: int
    played_changed: int


def history_feature_count(game: GameDef) -> int:
    del game
    return HISTORY * STEP_FEATURES


def turns_actions_history_feature_count(game: GameDef) -> int:
    return turns_actions_feature_count(game) + history_feature_count(game)


def make_step_record(
    requested: int,
    played: int,
    desired: int,
    override: bool,
    previous: ActionStep | None = None,
) -> ActionStep:
    """One history record, with change flags against `previous` or noop at the start."""
    prev_requested = previous.requested if previous is not None else 0
    prev_played = previous.played if previous is not None else 0
    return ActionStep(
        int(requested),
        int(played),
        int(desired),
        int(bool(override)),
        int(int(requested) != prev_requested),
        int(int(played) != prev_played),
    )


def _one_hot(out: np.ndarray, at: int, value: int, width: int) -> None:
    if 0 <= value < width:
        out[at + value] = 1.0


def encode_history(history: Sequence[ActionStep]) -> np.ndarray:
    """Encode previous steps, newest first, as a float32 vector of `HISTORY` blocks."""
    out = np.zeros(HISTORY * STEP_FEATURES, dtype=np.float32)
    for lag, step in enumerate(history[:HISTORY]):
        at = lag * STEP_FEATURES
        _one_hot(out, at, step.requested, ACTIONS)
        at += ACTIONS
        _one_hot(out, at, step.played, ACTIONS)
        at += ACTIONS
        _one_hot(out, at, step.desired, DESIRED)
        at += DESIRED
        out[at] = float(bool(step.override))
        at += OVERRIDE
        out[at] = float(bool(step.requested_changed))
        out[at + 1] = float(bool(step.played_changed))
    return out


class TurnsActionsHistoryView(TurnsActionsView):
    """`maze_turns_actions` and the previous steps' action state after it."""

    def _build(self, vram: bytes) -> None:
        super()._build(vram)
        self.history: tuple[ActionStep, ...] = ()

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        base = super().observe(state, vram)
        return np.concatenate([base, encode_history(self.history)])
