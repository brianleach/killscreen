import os
from pathlib import Path

import pytest

from killscreen.env import KillscreenEnv
from killscreen.game import load_game

DKONGJR_TOML = Path(__file__).resolve().parents[1] / "games" / "dkongjr.toml"
PLAYING = 0x0C

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


def test_dkongjr_definition_loads():
    game = load_game(DKONGJR_TOML)
    assert game.mame_set == "dkongjr"
    assert game.screen_rotation == 270
    assert game.level_offset == 0
    assert game.action_names() == [
        "noop",
        "left",
        "right",
        "up",
        "down",
        "jump",
        "jump_left",
        "jump_right",
    ]
    assert game.action_input_string("jump_left") == "left+jump"
    assert game.done[0].field == "lives"
    assert game.reward.potential_field == "junior_y"
    assert game.reward.potential_scale == -1.0
    keys = set(game.state_keys())
    for expected in ("score", "lives", "level", "screen", "screen_index", "mode", "step"):
        assert expected in keys
    for expected in ("junior_x", "junior_on_vine", "junior_has_key", "keys_left", "bonus_left"):
        assert expected in keys
    for expected in ("snapjaw_4_x", "release_9_active", "bird_9_egg", "block_5_y", "rope_1_x"):
        assert expected in keys
    for expected in ("fruit_4_falling", "vine_pos_20_x", "vine_y0_20_y", "vine_y1_20_y"):
        assert expected in keys


def test_dkongjr_pose_and_facing_share_a_byte():
    ram = load_game(DKONGJR_TOML).ram
    assert ram["junior_pose"].address == ram["junior_faces_right"].address
    assert [ram["junior_pose"].decode([raw]) for raw in (0x05, 0x88)] == [5, 8]
    assert [ram["junior_faces_right"].decode([raw]) for raw in (0x05, 0x88)] == [0, 1]


@pytest.fixture(scope="module")
def env():
    e = KillscreenEnv("dkongjr", sticky_action_prob=0.0, start_delay_max_frames=0)
    yield e
    e.close()


@needs_roms
def test_dkongjr_starts_on_the_jungle(env):
    _, info = env.reset(seed=0)
    state = env.last_state
    assert (info["lives"], info["score"], info["level_display"]) == (3, 0, 1)
    assert (state["mode"], state["step"], state["screen"]) == (3, PLAYING, 2)
    assert (state["junior_alive"], state["junior_x"], state["junior_y"]) == (1, 24, 232)
    assert (state["bonus_start"], state["bonus_left"], state["keys_left"]) == (50, 50, 6)
    assert [state[f"snapjaw_{i}_active"] for i in range(5)] == [1, 1, 1, 0, 0]
    # The first vine of the table is the one the key hangs on.
    assert (state["vine_pos_0_x"], state["vine_y0_0_y"], state["vine_y1_0_y"]) == (107, 24, 48)


@needs_roms
def test_dkongjr_walks_then_jumps_onto_a_vine_and_climbs(env):
    env.reset(seed=0)
    names = env.game.action_names()
    for _ in range(3):
        env.step(names.index("right"))
    assert env.last_state["junior_x"] > 24
    assert env.last_state["junior_y"] == 232

    env.reset(seed=0)
    env.step(names.index("jump_right"))
    state = env.last_state
    assert (state["junior_on_vine"], state["junior_x"]) == (1, 19)
    vines = [state[f"vine_pos_{i}_x"] for i in range(21)]
    assert 19 in vines
    y = state["junior_y"]
    gained = sum(env.step(names.index("up"))[1] for _ in range(8))
    assert env.last_state["junior_y"] < y
    assert gained == y - env.last_state["junior_y"]


@needs_roms
def test_dkongjr_games_end_when_the_last_life_is_lost(env):
    for _ in range(2):  # the second game starts from a reset after a game over
        env.reset(seed=0)
        lives = [3]
        right = env.game.action_names().index("right")
        for _ in range(1000):  # walks off the first island into the water
            _, _, terminated, _, info = env.step(right)
            if info["lives"] != lives[-1]:
                lives.append(info["lives"])
            if terminated:
                break
        assert terminated
        assert lives == [3, 2, 1, 0]
