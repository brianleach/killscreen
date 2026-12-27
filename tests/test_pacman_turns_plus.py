import os

import numpy as np
import pytest
from test_pacman_turns import GAME, NAMES, RING, _state, _vram

from killscreen.env import KillscreenEnv
from killscreen.pacman_ahead import RIGHT
from killscreen.pacman_turns import TurnsView, turns_feature_count
from killscreen.pacman_turns_plus import (
    ACTIONS,
    CLOCKS,
    COUNTERS,
    ELROY,
    FACING,
    GHOST,
    PACMAN_POSITION,
    RELEASE,
    TurnsPlusView,
    turns_plus_feature_count,
)


def _extra(view, state, vram):
    seen = view.observe(state, vram)
    start = turns_feature_count(GAME)
    assert len(seen) == turns_plus_feature_count(GAME)
    return seen[start:]


def test_the_extra_values_follow_the_turns_view():
    vram = _vram(RING)
    state = _state({"blinky": RIGHT}, pacman=(4, 0), blinky=(4, 0))
    base = TurnsView(GAME, vram).observe(state, vram)
    plus = TurnsPlusView(GAME, vram)
    plus.last_action = 3
    seen = plus.observe(state, vram)
    assert np.array_equal(seen[: turns_feature_count(GAME)], base)
    extra = seen[turns_feature_count(GAME) :]
    assert extra[3] == 1.0 and extra[:3].sum() == 0 and extra[4] == 0


def test_positions_ghosts_and_release_counters_are_in_the_extra_values():
    vram = _vram(RING)
    state = _state({"blinky": RIGHT}, pacman=(4, 0), blinky=(4, 0))
    state |= {
        "pacman_x": 128,
        "pacman_y": 196,
        "blinky_x": 100,
        "blinky_y": 120,
        "blinky_state": 2,
        "blinky_frightened": 1,
        "ghost_dot_counter": 32,
        "pinky_counter": 7,
        "inky_counter": 17,
        "clyde_counter": 60,
        "died_in_level": 1,
        "home_timer": 128,
        "elroy1_flag": 1,
        "elroy2_flag": 0,
    }
    extra = _extra(TurnsPlusView(GAME, vram), state, vram)
    at = ACTIONS
    assert np.allclose(extra[at : at + 2], [128 / 256, 196 / 256])
    at += PACMAN_POSITION + FACING
    assert np.allclose(extra[at : at + 4], [100 / 256, 120 / 256, 2 / 3, 1.0])
    at += GHOST * len(NAMES) + CLOCKS + COUNTERS + ELROY
    assert np.allclose(
        extra[at : at + RELEASE],
        [32 / 64, 7 / 64, 17 / 64, 60 / 64, 1.0, 128 / 256, 1.0, 0.0],
    )


@pytest.mark.parametrize(
    ("level", "remaining", "first", "second"),
    [(20, 100, 1.0, 0.0), (20, 50, 1.0, 1.0), (0, 100, 0.0, 0.0), (0, 5, 1.0, 1.0)],
)
def test_the_elroy_flags_follow_the_level_table(level, remaining, first, second):
    vram = _vram(RING)
    state = _state(pacman=(4, 0)) | {"level": level, "dots_remaining": remaining}
    extra = _extra(TurnsPlusView(GAME, vram), state, vram)
    at = ACTIONS + PACMAN_POSITION + FACING + GHOST * len(NAMES) + CLOCKS + COUNTERS
    assert extra[at : at + 2].tolist() == [first, second]


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_env_puts_the_last_action_played_in_the_view():
    env = KillscreenEnv(
        "pacman", obs_mode="maze_turns_plus", sticky_action_prob=0, start_delay_max_frames=0
    )
    try:
        start = turns_feature_count(GAME)
        obs, _ = env.reset(seed=0)
        assert obs[start : start + ACTIONS].tolist() == [1, 0, 0, 0, 0]
        obs, *_ = env.step(3)
        assert obs[start : start + ACTIONS].tolist() == [0, 0, 0, 1, 0]
    finally:
        env.close()
