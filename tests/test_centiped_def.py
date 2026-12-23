import os
from pathlib import Path

import numpy as np
import pytest

from killscreen.env import KillscreenEnv
from killscreen.game import load_game
from killscreen.mame import MameBridgeError

CENTIPED_TOML = Path(__file__).resolve().parents[1] / "games" / "centiped.toml"

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


def test_centiped_definition_loads():
    game = load_game(CENTIPED_TOML)
    assert game.mame_set == "centiped"
    assert game.screen_rotation == 270
    moves = ["noop", "up", "down", "left", "right"]
    fires = ["fire", "up_fire", "down_fire", "left_fire", "right_fire"]
    assert game.action_names() == moves + fires
    assert game.action_input_string("noop") == "noop"
    assert game.action_input_string("left_fire") == "fire+roll_x:4"
    assert game.done[0].field == "lives"
    assert set(game.counters) == {"level"}
    keys = set(game.state_keys())
    for expected in ("score", "lives", "segments_left", "player_x", "spider_y", "visitor_look"):
        assert expected in keys
    for expected in ("piece_0_x", "piece_11_dead", "col_0_row_2", "col_29_row_30"):
        assert expected in keys


def test_centiped_tilemap_addresses():
    ram = load_game(CENTIPED_TOML).ram
    # The bottom left mushroom a centipede can leave, and the top right one.
    assert ram["col_0_row_2"].address == 0x0402
    assert ram["col_29_row_30"].address == 0x07BE


@pytest.fixture(scope="module")
def env():
    e = KillscreenEnv("centiped", sticky_action_prob=0.0, start_delay_max_frames=0)
    yield e
    e.close()


def _do(env, action, steps=1):
    for _ in range(steps):
        _, _, _, _, info = env.step(env.game.action_names().index(action))
    return info


@needs_roms
def test_centiped_starts_ready_to_play(env):
    _, info = env.reset(seed=0)
    state = env.last_state
    assert (info["lives"], info["score"], info["level_display"]) == (3, 0, 1)
    assert (state["attract"], state["player_look"], state["pause_timer"]) == (0, 16, 0)
    assert (state["player_x"], state["player_y"]) == (128, 8)
    assert (state["segments_left"], state["centipede_length"]) == (12, 12)
    assert [state[f"piece_{i}_body"] for i in range(12)] == [0] + [1] * 11
    mushrooms = [v for k, v in state.items() if k.startswith("col_") and v]
    assert 30 <= len(mushrooms) <= 46
    assert set(mushrooms) == {15}


@needs_roms
def test_centiped_trackball_moves_a_tile_a_step(env):
    env.reset(seed=0)
    for action, x in (("left", 136), ("left", 144), ("noop", 144), ("right", 136)):
        _do(env, action)
        assert env.last_state["player_x"] == x
    _do(env, "right", 40)
    assert env.last_state["player_x"] == 11
    _do(env, "left", 40)
    assert env.last_state["player_x"] == 244


@needs_roms
def test_centiped_start_delay_changes_the_mushrooms_not_the_start():
    e = KillscreenEnv("centiped", sticky_action_prob=0.0, start_delay_max_frames=30)
    try:
        fields = set()
        for seed in range(6):
            e.reset(seed=seed)
            state = e.last_state
            assert (state["player_x"], state["player_y"], state["segments_left"]) == (128, 8, 12)
            assert state["piece_0_y"] == 240  # the centipede has just come in
            fields.add(tuple(k for k, v in state.items() if k.startswith("col_") and v))
        assert len(fields) >= 3
    finally:
        e.close()


@needs_roms
def test_centiped_load_puts_the_trackball_back(env):
    env.reset(seed=0)
    bridge = env._bridge
    roll = env.game.action_input_string("left")
    ram = (0, 0x800)
    _do(env, "left", 3)
    bridge.save_state("ball")
    bridge.step(roll, 1)
    saved = [bridge.step(roll, 4, range_read=ram) for _ in range(10)]
    # Leaves the ball turned by a count the game would take for a move.
    bridge.step("roll_x:3+roll_y:-1", 3)
    bridge.step(roll, 1)
    bridge.load_state("ball")
    for _, pixels, work_ram in saved:
        _, again, ram_again = bridge.step(roll, 4, range_read=ram)
        assert ram_again == work_ram
        assert np.array_equal(again, pixels)


@needs_roms
def test_centiped_states_keep_the_ball_through_a_reset_and_into_another_env(env, tmp_path):
    env.reset(seed=0)
    ram = (0, 0x800)
    # Not a multiple of 16: the game sees only the ball's last four bits.
    env._bridge.step("roll_x:3", 7)
    env._bridge.save_state("kept")
    env._bridge.keep_state("kept", tmp_path / "kept.sta")

    def replay(bridge, name):
        bridge.step("noop", 1)
        bridge.load_state(name)
        return [bridge.step("fire+roll_x:-3", 4, range_read=ram)[2] for _ in range(10)]

    first = replay(env._bridge, "kept")
    env.reset(seed=0)
    assert replay(env._bridge, "kept") == first

    other = KillscreenEnv("centiped", sticky_action_prob=0.0, start_delay_max_frames=0)
    try:
        other._bridge.add_state("there", tmp_path / "kept.sta")
        assert replay(other._bridge, "there") == first
        _, info = other.reset(options={"state": "there", "frames": 4})
        assert (info["level"], info["score"]) == (0, env.last_state["score"])
        other._bridge.add_state("no ball", tmp_path / "kept.sta")
        other._bridge._state_path("no ball").with_suffix(".sta.axes").unlink()
        with pytest.raises(MameBridgeError, match="no trackball position"):
            other._bridge.load_state("no ball")
    finally:
        other.close()


@needs_roms
def test_centiped_game_ends_when_the_last_life_is_lost(env):
    env.reset(seed=0)
    fire = env.game.action_names().index("fire")
    lives = [3]
    for _ in range(4000):
        _, reward, terminated, _, info = env.step(fire)
        if info["lives"] != lives[-1]:
            lives.append(info["lives"])
            assert reward <= -400.0  # -500, plus points paid in the same step
        if terminated:
            break
    assert terminated
    assert lives == [3, 2, 1, 0]
    assert info["score"] > 0
    _, info = env.reset(seed=0)
    assert (info["lives"], info["score"]) == (3, 0)


@needs_roms
def test_practice_start_brings_back_the_counters(tmp_path):
    # Counts pieces shot instead of waves, and saves at the first one.
    text = CENTIPED_TOML.read_text().replace(
        'field = "segments_left", op = "==", value = 0',
        'field = "segments_left", op = "<", value = 12',
    )
    path = tmp_path / "centiped.toml"
    path.write_text(text + '\n[practice]\nfield = "segments_left"\nsave_at = [11]\n')
    e = KillscreenEnv(path, sticky_action_prob=0.0, start_delay_max_frames=0, practice_prob=1.0)
    try:
        _, info = e.reset(seed=0)
        assert (info["practice_start"], info["level"]) == (0, 0)
        for _ in range(500):
            _, _, _, _, info = e.step(5)
            if info["level"]:
                break
        assert info["level"] == 1
        # The condition still holds, and is not counted again.
        for _ in range(3):
            _, _, _, _, info = e.step(5)
        assert info["level"] == 1
        _, info = e.reset()
        assert (info["practice_start"], info["level"]) == (1, 1)
        assert e.last_state["segments_left"] == 11
    finally:
        e.close()
