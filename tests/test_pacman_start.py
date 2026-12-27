import os
from collections import Counter
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from killscreen import pacman_start
from killscreen.env import KillscreenEnv
from killscreen.pacman_start import (
    ALL_DOTS,
    DIFFICULTY,
    DOTS_EATEN,
    KILLSCREEN,
    LEVEL,
    LIVES,
    PLAYING,
    PacmanStart,
    level_writes,
    start_at,
)


def _writes(level, pointer, *, lives=None):
    out = {
        LEVEL: (level - 2) % 256,
        DOTS_EATEN: ALL_DOTS,
        DIFFICULTY: pointer & 0xFF,
        DIFFICULTY + 1: pointer >> 8,
    }
    if lives is not None:
        out[LIVES] = lives
    return out


def test_level_writes_clear_the_board_before():
    assert level_writes(2) == _writes(2, 0x0068)
    assert level_writes(21) == _writes(21, 0x007B)
    assert level_writes(256) == _writes(256, 0x007B)
    # The byte wraps, so level 1 is loaded by clearing the kill screen level.
    assert level_writes(1) == _writes(1, 0x0067)
    assert level_writes(21, lives=2) == _writes(21, 0x007B, lives=2)


def test_the_difficulty_pointer_lands_on_the_target_levels_entry():
    # The clear routine advances the pointer by one, stopping at the last entry 0x14.
    for level, entry in ((1, 0), (2, 1), (3, 2), (20, 19), (21, 20), (22, 20), (256, 20)):
        writes = level_writes(level)
        pointer = writes[DIFFICULTY] + 256 * writes[DIFFICULTY + 1]
        assert pointer + 1 == 0x0068 + entry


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


class _FakeEnv(gym.Env):
    def __init__(self, practice=0):
        self.np_random = np.random.default_rng(0)
        self.practice = practice
        self.calls = []
        self.game = "fake-game"
        self.action_space = gym.spaces.Discrete(1)
        self.observation_space = gym.spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        self.calls.append((seed, options))
        return 0, {"practice_start": self.practice}


def test_the_wrapper_starts_fresh_episodes_and_leaves_the_others(monkeypatch):
    started = []

    def fake_start(env, level, *, lives=None, delay=0):
        started.append((level, lives, delay))
        return "new", {"level_display": level}

    monkeypatch.setattr(pacman_start, "start_at", fake_start)
    env = _FakeEnv()
    wrapped = PacmanStart(env, 21, lives=2)
    assert wrapped.game == "fake-game"
    assert wrapped.reset(seed=1) == ("new", {"level_display": 21})
    assert started == [(21, 2, 0)]
    env.practice = 1
    assert wrapped.reset() == (0, {"practice_start": 1})
    env.practice = 0
    wrapped.reset(options={"state": "slot", "frames": 1})
    assert len(started) == 1
    wrapped = PacmanStart(env, 21, delay_max_frames=5)
    wrapped.reset()
    assert 0 <= started[-1][2] <= 5


def test_a_negative_delay_is_refused():
    env = SimpleNamespace(last_state={"game_state": PLAYING, "level_substate": PLAYING})
    with pytest.raises(ValueError, match="delay"):
        start_at(env, 21, delay=-1)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_a_delay_runs_frames_of_live_play_after_the_jump():
    env = KillscreenEnv("pacman", sticky_action_prob=0, start_delay_max_frames=0, obs_mode="maze")
    try:
        env.reset(seed=0)
        start_at(env, 21)
        no_delay = env.last_state["mode_timer"]
        env.reset(seed=0)
        start_at(env, 21, delay=3)
        assert env.last_state["mode_timer"] == no_delay + 3
    finally:
        env.close()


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
        # The difficulty pointer sits on the table's last entry (0x14) and the blue time is
        # 1 unit, so the ghosts do not turn blue on level 21.
        assert env._bridge.read([(0x4E0A, 1), (0x4E0B, 1), (0x4DBD, 1), (0x4DBE, 1)]) == [
            0x7C,
            0,
            1,
            0,
        ]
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
        # The pointer stays on the last entry, so level 22 keeps the hardest board.
        assert env._bridge.read([(0x4E0A, 1), (0x4DBD, 1), (0x4DBE, 1)]) == [0x7C, 1, 0]
        # Lives are written and kept through the level load; level 2 has 5 seconds of blue.
        obs, info = start_at(env, 2, lives=2)
        assert (env.last_state["level"], env.last_state["lives"], info["lives"]) == (1, 2, 2)
        assert env._bridge.read([(0x4E0A, 1), (0x4DBD, 1), (0x4DBE, 1)]) == [0x69, 0x58, 0x02]
        # Level 1 is reached through the byte's wrap and has its full board, with 6 seconds of
        # blue.
        obs, info = start_at(env, 1)
        assert (env.last_state["level"], info["level_display"]) == (0, 1)
        assert env._bridge.read([(0x4E0A, 1), (0x4DBD, 1), (0x4DBE, 1)]) == [0x68, 0xD0, 0x02]
        tiles = Counter(env.last_vram)
        assert (tiles[0x10], tiles[0x14]) == (240, 4)
        # Level 3 follows the intermission after level 2, with 4 seconds of blue.
        obs, info = start_at(env, 3)
        assert (env.last_state["level"], info["level_display"]) == (2, 3)
        assert env._bridge.read([(0x4E0A, 1), (0x4DBD, 1), (0x4DBE, 1)]) == [0x6A, 0xE0, 0x01]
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
