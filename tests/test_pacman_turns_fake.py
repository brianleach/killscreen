import os

import numpy as np
import pytest
from test_pacman_turns import GAME, RING, _state, _vram

from killscreen.env import KillscreenEnv
from killscreen.pacman_turns_fake import TurnsFakeView, turns_fake_feature_count
from killscreen.pacman_turns_plus import TurnsPlusView, turns_plus_feature_count


def _fake(view, state, vram):
    seen = view.observe(state, vram)
    assert len(seen) == turns_fake_feature_count(GAME)
    return seen[turns_plus_feature_count(GAME) :]


def test_the_fake_values_follow_the_plus_view():
    vram = _vram(RING)
    state = _state(pacman=(4, 0))
    base = TurnsPlusView(GAME, vram).observe(state, vram)
    fake = TurnsFakeView(GAME, vram).observe(state, vram)
    assert np.array_equal(fake[: len(base)], base)
    assert len(fake) == len(base) + 8
    # With no ghost out, the open ways (left and right) fake out and live.
    extra = fake[len(base) :]
    assert extra.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]


def test_a_ghost_on_the_out_tile_blocks_the_fake():
    vram = _vram(RING)
    state = _state({"blinky": None}, pacman=(4, 0), blinky=(5, 0))
    extra = _fake(TurnsFakeView(GAME, vram), state, vram)
    # Column 5 is to the left of column 4: left is slot 2 in up, down, left, right order.
    assert extra[4] == 0.0 and extra[5] == 0.0


def test_the_fake_values_are_zero_when_play_is_stopped():
    vram = _vram(RING)
    state = _state(pacman=(4, 0)) | {"level_substate": 0}
    assert _fake(TurnsFakeView(GAME, vram), state, vram).tolist() == [0.0] * 8


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_env_produces_the_fake_view():
    env = KillscreenEnv(
        "pacman", obs_mode="maze_turns_fake", sticky_action_prob=0, start_delay_max_frames=0
    )
    try:
        obs, _ = env.reset(seed=0)
        assert len(obs) == turns_fake_feature_count(GAME)
        assert np.isfinite(obs).all()
        obs, *_ = env.step(3)
        assert len(obs) == turns_fake_feature_count(GAME)
    finally:
        env.close()
