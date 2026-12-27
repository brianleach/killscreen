import os
from collections import Counter
from types import SimpleNamespace

import pytest

from killscreen import pacman_start
from killscreen.env import KillscreenEnv
from killscreen.pacman_start import (
    ALL_DOTS,
    DOTS_EATEN,
    KILLSCREEN,
    LEVEL,
    LIVES,
    PLAYING,
    level_writes,
    start_at,
)


def test_level_writes_clear_the_board_before():
    assert level_writes(2) == {LEVEL: 0, DOTS_EATEN: ALL_DOTS}
    assert level_writes(21) == {LEVEL: 19, DOTS_EATEN: ALL_DOTS}
    assert level_writes(256) == {LEVEL: 254, DOTS_EATEN: ALL_DOTS}
    # The byte wraps, so level 1 is loaded by clearing the kill screen level.
    assert level_writes(1) == {LEVEL: 255, DOTS_EATEN: ALL_DOTS}
    assert level_writes(21, lives=2) == {LEVEL: 19, DOTS_EATEN: ALL_DOTS, LIVES: 2}


def test_levels_outside_1_to_256_are_refused():
    for level in (0, 257, -1):
        with pytest.raises(ValueError, match="1 to 256"):
            level_writes(level)


def test_start_at_needs_a_game_in_play():
    env = SimpleNamespace(last_state={"game_state": PLAYING, "level_substate": 0, "death_flag": 0})
    with pytest.raises(RuntimeError, match="in play"):
        start_at(env, 21)
    env = SimpleNamespace(
        last_state={"game_state": PLAYING, "level_substate": PLAYING, "death_flag": 1}
    )
    with pytest.raises(RuntimeError, match="in play"):
        start_at(env, 21)


def test_a_level_that_never_starts_raises(monkeypatch):
    monkeypatch.setattr(pacman_start, "MOST_FRAMES", 3)
    steps = []

    def step(*args, **kwargs):
        steps.append(args)
        return [13, 0, ALL_DOTS, PLAYING], None, None

    bridge = SimpleNamespace(write=lambda values: None, step=step)
    env = SimpleNamespace(
        last_state={"game_state": PLAYING, "level_substate": PLAYING, "death_flag": 0},
        _bridge=bridge,
    )
    with pytest.raises(RuntimeError, match="never started"):
        start_at(env, 21)
    assert len(steps) == 3


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_a_written_start_is_played_and_clears_to_the_next_level():
    env = KillscreenEnv("pacman", sticky_action_prob=0, start_delay_max_frames=0, obs_mode="maze")
    try:
        env.reset(seed=0)
        obs, info = start_at(env, 21)
        state = env.last_state
        assert (state["level"], info["level_display"], state["dots_eaten"]) == (20, 21, 0)
        assert (state["game_state"], state["level_substate"], state["death_flag"]) == (
            PLAYING,
            PLAYING,
            0,
        )
        assert (state["lives"], info["lives"]) == (3, 3)
        assert (state["pacman_x"], state["pacman_y"]) == (128, 196)
        assert (
            state["blinky_x"],
            state["blinky_y"],
            state["pinky_x"],
            state["pinky_y"],
            state["inky_x"],
            state["inky_y"],
            state["clyde_x"],
            state["clyde_y"],
        ) == (129, 100, 128, 124, 144, 124, 112, 124)
        tiles = Counter(env.last_vram)
        assert (tiles[0x10], tiles[0x14]) == (240, 4)
        # The board the game loads is the one it would after clearing level 21.
        env._bridge.write({DOTS_EATEN: ALL_DOTS})
        for _ in range(200):
            obs, _, _, _, info = env.step(0)
            state = env.last_state
            if (
                state["level_substate"] == PLAYING
                and state["level"] == 21
                and state["dots_eaten"] == 0
            ):
                break
        else:
            raise AssertionError("level 22 never started")
        assert info["level_display"] == 22
        # Lives are written and kept through the level load.
        obs, info = start_at(env, 2, lives=2)
        assert (env.last_state["level"], env.last_state["lives"], info["lives"]) == (1, 2, 2)
        # Level 1 is reached through the byte's wrap and has its full board.
        obs, info = start_at(env, 1)
        assert (env.last_state["level"], info["level_display"]) == (0, 1)
        tiles = Counter(env.last_vram)
        assert (tiles[0x10], tiles[0x14]) == (240, 4)
    finally:
        env.close()


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_kill_screen_starts_with_its_board_spoiled():
    env = KillscreenEnv("pacman", sticky_action_prob=0, start_delay_max_frames=0, obs_mode="maze")
    try:
        env.reset(seed=0)
        obs, info = start_at(env, KILLSCREEN)
        state = env.last_state
        assert (state["level"], info["level_display"], state["dots_eaten"]) == (255, 256, 0)
        assert state["level_substate"] == PLAYING
        tiles = Counter(env.last_vram)
        # Only the left part of the board keeps its dots; the rest is drawn with the overflowed
        # fruit table, so the board cannot be cleared.
        assert tiles[0x10] < 240 and tiles[0x14] < 4
        assert (tiles[0x10], tiles[0x14]) == (121, 2)
    finally:
        env.close()


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_a_started_board_has_no_frames_of_the_board_before():
    env = KillscreenEnv("pacman", sticky_action_prob=0, start_delay_max_frames=0)
    try:
        env.reset(seed=0)
        obs, info = start_at(env, 21)
        assert (obs == obs[-1]).all()
        assert info["level_display"] == 21
    finally:
        env.close()
