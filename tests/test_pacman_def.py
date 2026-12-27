import os
from pathlib import Path

import pytest

from killscreen.game import load_game
from killscreen.mame import MameBridge

PACMAN_TOML = Path(__file__).resolve().parents[1] / "games" / "pacman.toml"


def test_pacman_definition_loads():
    game = load_game(PACMAN_TOML)
    assert game.mame_set == "pacman"
    assert game.screen_rotation == 90
    assert game.action_names() == ["noop", "up", "down", "left", "right"]
    assert game.action_input_string("left") == "left"
    assert game.action_input_string("noop") == "noop"
    assert [g.name for g in game.ghosts] == ["blinky", "pinky", "inky", "clyde"]
    assert game.start.boot_frames == 360
    assert game.done[0].field == "lives"
    keys = game.state_keys()
    for expected in (
        "score",
        "lives",
        "level",
        "dots_remaining",
        "pacman_x",
        "pacman_y",
        "energizer_timer",
        "death_flag",
        "game_state",
        "level_substate",
        "blinky_x",
        "blinky_frightened",
        "clyde_state",
    ):
        assert expected in keys


def test_the_clock_and_the_pictures_are_not_in_the_vector_older_checkpoints_were_trained_on():
    game = load_game(PACMAN_TOML)
    left_out = (
        {"mode_timer"}
        | {key for key in game.state_keys() if key.endswith("_sprite")}
        | {
            "ghost_dot_counter",
            "pinky_counter",
            "inky_counter",
            "clyde_counter",
            "died_in_level",
            "home_timer",
            "elroy1_flag",
            "elroy2_flag",
        }
    )
    assert len(left_out) == 14 and left_out <= set(game.state_keys())
    assert [key for key, _ in game.feature_fields()] == [
        key for key in game.state_keys() if key not in left_out
    ]
    assert len(game.feature_fields()) == 29


@pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)
def test_pacman_live_state_matches_definition():
    game = load_game(PACMAN_TOML)
    reads, _ = game.read_specs()
    with MameBridge(game.mame_set, inputs=game.inputs) as bridge:
        s = game.start
        bridge.step("noop", s.boot_frames)
        bridge.step("coin", s.coin_frames)
        bridge.step("noop", s.coin_gap_frames)
        bridge.step("start", s.start_frames)
        values, _, _ = bridge.step("noop", s.ready_frames, reads=reads)
        state = game.decode_state(values)

    assert state["game_state"] == 3
    assert state["level_substate"] == 3
    assert state["lives"] == 3
    assert state["level"] == 0
    assert state["score"] == 0
    assert state["dots_eaten"] == 0
    assert state["dots_remaining"] == 244
    assert state["death_flag"] == 0
    assert state["energizer_timer"] == 0
    assert state["ghosts_eaten"] == 0
    assert state["credits"] == 0
    # Start position: pixel Y=0xC4, X=0x80 (tile 0x38, 0x2E).
    assert abs(state["pacman_y"] - 0xC4) <= 2
    assert abs(state["pacman_x"] - 0x80) <= 2
    # Ghosts are out of the house at READY; positions are nonzero pixels.
    for ghost in ("blinky", "pinky", "inky", "clyde"):
        assert state[f"{ghost}_x"] > 0
        assert state[f"{ghost}_y"] > 0
        assert state[f"{ghost}_frightened"] == 0
