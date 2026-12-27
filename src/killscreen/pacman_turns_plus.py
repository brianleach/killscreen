"""The maze_turns view with exact state features appended.

The first `turns_feature_count` values are the same as `maze_turns`. After them come the last
action actually played (a sticky action repeats it), Pac-Man's pixel position and facing, each
ghost's pixel position, state and frightened flag, the raw clocks, dots, level and lives, the
Cruise Elroy flags, and the ghost house release counters. New values go only at the end, so a
checkpoint trained on a shorter view can read the first values it was trained on.
"""

from __future__ import annotations

import numpy as np

from killscreen.game import GameDef
from killscreen.pacman_ahead import SPEEDS, _from_level
from killscreen.pacman_turns import TurnsView, turns_feature_count

ACTIONS = 5
PACMAN_POSITION = 2
FACING = 5
GHOST = 4
CLOCKS = 2
COUNTERS = 4
ELROY = 2
RELEASE = 8


def extra_feature_count(game: GameDef) -> int:
    return (
        ACTIONS
        + PACMAN_POSITION
        + FACING
        + GHOST * len(game.ghosts)
        + CLOCKS
        + COUNTERS
        + ELROY
        + RELEASE
    )


def turns_plus_feature_count(game: GameDef) -> int:
    return turns_feature_count(game) + extra_feature_count(game)


class TurnsPlusView(TurnsView):
    """`maze_turns` and the exact state after it."""

    def _build(self, vram: bytes) -> None:
        super()._build(vram)
        self.last_action = 0

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        base = super().observe(state, vram)
        return np.concatenate([base, self._extra(state)])

    def _extra(self, state: dict[str, int]) -> np.ndarray:
        out = np.zeros(extra_feature_count(self.game), dtype=np.float32)
        i = 0
        if 0 <= self.last_action < ACTIONS:
            out[i + self.last_action] = 1.0
        i += ACTIONS
        out[i] = state.get("pacman_x", 0) / 256.0
        out[i + 1] = state.get("pacman_y", 0) / 256.0
        i += PACMAN_POSITION
        facing = self.facing.get("pacman", 0)
        if 0 <= facing < FACING:
            out[i + facing] = 1.0
        i += FACING
        for ghost in self.game.ghosts:
            name = ghost.name
            out[i] = state.get(f"{name}_x", 0) / 256.0
            out[i + 1] = state.get(f"{name}_y", 0) / 256.0
            out[i + 2] = state.get(f"{name}_state", 0) / 3.0
            out[i + 3] = float(bool(state.get(f"{name}_frightened", 0)))
            i += GHOST
        out[i] = min(state.get("mode_timer", 0), 65535) / 65535.0
        out[i + 1] = min(state.get("energizer_timer", 0), 1024) / 1024.0
        i += CLOCKS
        out[i] = state.get("dots_remaining", 0) / 244.0
        out[i + 1] = state.get("dots_eaten", 0) / 244.0
        out[i + 2] = state.get("level", 0) / 255.0
        out[i + 3] = state.get("lives", 0) / 5.0
        i += COUNTERS
        speeds = _from_level(SPEEDS, state.get("level", 0))
        remaining = state.get("dots_remaining", 244)
        out[i] = float(remaining <= speeds[5])
        out[i + 1] = float(remaining <= speeds[6])
        i += ELROY
        out[i] = min(state.get("ghost_dot_counter", 0), 64) / 64.0
        out[i + 1] = min(state.get("pinky_counter", 0), 64) / 64.0
        out[i + 2] = min(state.get("inky_counter", 0), 64) / 64.0
        out[i + 3] = min(state.get("clyde_counter", 0), 64) / 64.0
        out[i + 4] = float(bool(state.get("died_in_level", 0)))
        out[i + 5] = min(state.get("home_timer", 0), 256) / 256.0
        out[i + 6] = float(bool(state.get("elroy1_flag", 0)))
        out[i + 7] = float(bool(state.get("elroy2_flag", 0)))
        return out
