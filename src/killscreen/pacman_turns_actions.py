"""The maze_turns view with the action state appended.

The first `turns_feature_count` values are the same as `maze_turns`. After them come the
buffered/desired direction, the last requested action, the last action actually played, a
flag for a sticky override, the dot-pause timer, and the direction being left while
cornering. Actions and directions share the 0..4 one-hot order: noop/none, up, down, left,
right. New values go only at the end, so a checkpoint trained on a shorter view can read
the first values it was trained on.
"""

from __future__ import annotations

import numpy as np

from killscreen.game import GameDef
from killscreen.pacman_turns import TurnsView, turns_feature_count

ACTIONS = 5
DESIRED = 5
CORNER = 5
OVERRIDE = 1
PAUSE = 1
# Pause frames are 0, 2 after a dot, or 7 after an energizer.
PAUSE_MAX = 7.0


def extra_feature_count(game: GameDef) -> int:
    del game
    return DESIRED + ACTIONS + ACTIONS + OVERRIDE + PAUSE + CORNER


def turns_actions_feature_count(game: GameDef) -> int:
    return turns_feature_count(game) + extra_feature_count(game)


class TurnsActionsView(TurnsView):
    """`maze_turns` and the action state after it."""

    def _build(self, vram: bytes) -> None:
        super()._build(vram)
        self.last_action = 0
        self.last_requested_action = 0
        self.sticky_override = False

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        base = super().observe(state, vram)
        return np.concatenate([base, self._extra(state)])

    def _extra(self, state: dict[str, int]) -> np.ndarray:
        out = np.zeros(extra_feature_count(self.game), dtype=np.float32)
        i = 0
        # The simulator keeps the buffered direction in the state; older views fall back
        # to the direction of the last played action.
        desired = state.get("pacman_desired", self.last_action)
        if 0 <= desired < DESIRED:
            out[i + desired] = 1.0
        i += DESIRED
        if 0 <= self.last_requested_action < ACTIONS:
            out[i + self.last_requested_action] = 1.0
        i += ACTIONS
        if 0 <= self.last_action < ACTIONS:
            out[i + self.last_action] = 1.0
        i += ACTIONS
        out[i] = float(bool(self.sticky_override))
        i += OVERRIDE
        pause = int(state.get("pacman_pause_frames", 0))
        out[i] = min(max(pause, 0), int(PAUSE_MAX)) / PAUSE_MAX
        i += PAUSE
        corner = state.get("pacman_corner_from", 0)
        if 0 <= corner < CORNER:
            out[i + corner] = 1.0
        return out
