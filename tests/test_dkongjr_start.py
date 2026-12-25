import os
from types import SimpleNamespace

import pytest

from killscreen import dkongjr_start
from killscreen.dkongjr_start import (
    CHAINS,
    ELECTRIC,
    JUNGLE,
    LEVEL,
    LIVES,
    ORDER,
    PLAYING,
    POINTER,
    SCREEN,
    SCREEN_LIST,
    SETUP,
    SPRINGBOARD,
    screen_writes,
    start_at,
)
from killscreen.env import KillscreenEnv


def _pointer(level, screen):
    writes = screen_writes(level, screen)
    return writes[POINTER] + 256 * writes[POINTER + 1]


def test_the_pointer_follows_the_games_list_of_screens():
    assert _pointer(1, JUNGLE) == SCREEN_LIST
    assert _pointer(2, SPRINGBOARD) == SCREEN_LIST + 3
    assert _pointer(3, CHAINS) == SCREEN_LIST + 7
    assert _pointer(5, JUNGLE) == SCREEN_LIST + 12
    assert _pointer(9, CHAINS) == _pointer(6, CHAINS) == SCREEN_LIST + 19


def test_screens_a_level_does_not_show_are_refused():
    with pytest.raises(ValueError, match="does not show"):
        screen_writes(1, SPRINGBOARD)
    with pytest.raises(ValueError, match="does not show"):
        screen_writes(2, ELECTRIC)
    for level in (0, 22):
        with pytest.raises(ValueError, match="1 to 21"):
            screen_writes(level, JUNGLE)


def test_a_screen_that_never_starts_raises(monkeypatch):
    monkeypatch.setattr(dkongjr_start, "MOST_FRAMES", 3)
    steps = []
    bridge = SimpleNamespace(
        write=lambda values: None,
        step=lambda *args, **kwargs: steps.append(args) or ([SETUP], None, None),
    )
    env = SimpleNamespace(last_state={"step": PLAYING}, _bridge=bridge)
    with pytest.raises(RuntimeError, match="never started"):
        start_at(env, 1, CHAINS)
    assert len(steps) == 3


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_a_written_start_is_played_and_comes_back_after_a_death(monkeypatch):
    # Without the wait the game's own code sets, the screen starts later.
    monkeypatch.setattr(dkongjr_start, "MOST_FRAMES", 147)
    env = KillscreenEnv("dkongjr", sticky_action_prob=0, start_delay_max_frames=0)
    try:
        env.reset(seed=0)
        flat = [screen for level in ORDER for screen in level]
        assert env._bridge.read([(SCREEN_LIST + i, 1) for i in range(len(flat))]) == flat
        env.step(2)
        obs, info = start_at(env, 2, CHAINS, lives=2)
        state = env.last_state
        assert (state["level"], state["screen"], state["lives"]) == (2, CHAINS, 2)
        assert (state["junior_x"], state["junior_y"], state["bonus_left"]) == (48, 240, 60)
        assert (state["keys_left"], info["level"], info["lives"]) == (6, 2, 2)
        # No frame of the screen before is left in the stack.
        assert (obs == obs[-1]).all()
        env._bridge.write({0x6200: 0})
        while env.last_state["step"] == PLAYING:
            env.step(0)
        with pytest.raises(RuntimeError, match="in play"):
            start_at(env, 2, CHAINS)
        while env.last_state["step"] != PLAYING:
            env.step(0)
        assert env._bridge.read([(SCREEN, 1), (LIVES, 1), (LEVEL, 1)]) == [CHAINS, 1, 2]
        # With the last key home the game moves on by its own list, from where the start pointed.
        env._bridge.write({0x6290: 0})
        while env.last_state["step"] == PLAYING:
            env.step(0)
        while env.last_state["step"] != PLAYING:
            env.step(0)
        assert env._bridge.read([(SCREEN, 1), (LEVEL, 1)]) == [JUNGLE, 3]
        assert env._bridge.read([(POINTER, 1)]) == [_pointer(3, JUNGLE) & 0xFF]
    finally:
        env.close()
