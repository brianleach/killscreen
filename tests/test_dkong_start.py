import os
from types import SimpleNamespace

import pytest

from killscreen import dkong_start
from killscreen.dkong_route import PLAYING
from killscreen.dkong_start import (
    BARRELS,
    CONVEYORS,
    ELEVATORS,
    HEIGHT,
    LEVEL,
    LIVES,
    ORDER,
    POINTER,
    RIVETS,
    SCREEN,
    SCREEN_LIST,
    screen_writes,
    start_at,
)
from killscreen.env import KillscreenEnv


def _pointer(level, screen, **visit):
    writes = screen_writes(level, screen, **visit)
    return writes[POINTER] + 256 * writes[POINTER + 1]


def test_the_pointer_follows_the_games_list_of_screens():
    assert _pointer(1, BARRELS) == SCREEN_LIST
    assert _pointer(2, ELEVATORS) == SCREEN_LIST + 3
    assert _pointer(3, CONVEYORS) == SCREEN_LIST + 6
    assert _pointer(5, BARRELS, visit=2) == SCREEN_LIST + 18
    assert _pointer(9, RIVETS) == _pointer(5, RIVETS)


def test_screens_a_level_does_not_show_are_refused():
    with pytest.raises(ValueError, match="does not show"):
        screen_writes(1, ELEVATORS)
    with pytest.raises(ValueError, match="does not show"):
        screen_writes(3, BARRELS, visit=1)
    with pytest.raises(ValueError, match="does not show"):
        screen_writes(5, BARRELS, visit=-1)
    with pytest.raises(ValueError, match="1 to 21"):
        screen_writes(22, BARRELS)


def test_a_screen_that_never_starts_raises(monkeypatch):
    monkeypatch.setattr(dkong_start, "MOST_FRAMES", 3)
    steps = []
    bridge = SimpleNamespace(
        write=lambda values: None,
        step=lambda *args, **kwargs: steps.append(args) or ([dkong_start.HOW_HIGH], None, None),
    )
    env = SimpleNamespace(last_state={"step": PLAYING}, _bridge=bridge)
    with pytest.raises(RuntimeError, match="never started"):
        start_at(env, 2, ELEVATORS)
    assert len(steps) == 3


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_a_written_start_is_played_and_comes_back_after_a_death(monkeypatch):
    # Without the wait the game's own code sets, the screen starts 208 frames later.
    monkeypatch.setattr(dkong_start, "MOST_FRAMES", 275)
    env = KillscreenEnv("dkong", sticky_action_prob=0, start_delay_max_frames=0)
    try:
        env.reset(seed=0)
        flat = [screen for level in ORDER for screen in level]
        assert env._bridge.read([(SCREEN_LIST + i, 1) for i in range(len(flat))]) == flat
        env.step(2)
        # "How high" shows as many Kongs as the game itself counts up to, also for the
        # screen the game is on already.
        start_at(env, 1, BARRELS)
        assert env._bridge.read([(HEIGHT, 1)]) == [1]
        obs, info = start_at(env, 4, BARRELS, visit=1, lives=2)
        assert env._bridge.read([(HEIGHT, 1)]) == [3]
        state = env.last_state
        assert (state["level"], state["screen"], state["lives"]) == (4, BARRELS, 2)
        assert (state["mario_x"], state["mario_y"], state["bonus_left"]) == (63, 240, 80)
        assert (info["level"], info["lives"]) == (4, 2)
        # No frame of the screen before is left in the stack.
        assert (obs == obs[-1]).all()
        env._bridge.write({0x6200: 0})
        while env.last_state["step"] == PLAYING:
            env.step(0)
        with pytest.raises(RuntimeError, match="in play"):
            start_at(env, 4, BARRELS, visit=1)
        while env.last_state["step"] != PLAYING:
            env.step(0)
        assert env._bridge.read([(SCREEN, 1), (LIVES, 1), (LEVEL, 1)]) == [BARRELS, 1, 4]
        # At the goal the game moves on by its own list, from where the start pointed.
        env._bridge.write({0x6203: 130, 0x6205: 0x30})
        while env.last_state["step"] == PLAYING:
            env.step(0)
        while env.last_state["step"] != PLAYING:
            env.step(0)
        assert env._bridge.read([(SCREEN, 1), (LEVEL, 1)]) == [ELEVATORS, 4]
    finally:
        env.close()
