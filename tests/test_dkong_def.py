import os
from pathlib import Path

import pytest

from killscreen.game import load_game
from killscreen.mame import MameBridge

DKONG_TOML = Path(__file__).resolve().parents[1] / "games" / "dkong.toml"


def test_dkong_definition_loads():
    game = load_game(DKONG_TOML)
    assert game.mame_set == "dkong"
    assert game.screen_rotation == 270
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
    assert game.action_input_string("jump") == "jump"
    assert game.action_input_string("jump_right") == "right+jump"
    assert game.start.ready_frames == 1020
    assert game.done[0].field == "lives"
    assert game.text is None
    keys = set(game.state_keys())
    for expected in (
        "score",
        "lives",
        "level",
        "screen",
        "mode",
        "step",
        "mario_x",
        "mario_y",
        "mario_jumping",
        "mario_jump_frames",
        "oil_lit",
        "bonus_left",
        "rivets_left",
        "rivet_0_present",
        "rivet_7_present",
        "barrel_0_status",
        "barrel_9_y",
        "fireball_0_x",
        "fireball_4_status",
        "ladder_pos_0_x",
        "ladder_y0_20_y",
        "ladder_y1_20_y",
    ):
        assert expected in keys
    assert game.reward.potential_field == "mario_y"
    assert game.reward.potential_scale == -1.0
    # Score is little-endian BCD.
    assert game.ram["score"].encoding == "bcd"
    assert game.ram["score"].order == "little"


@pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)
def test_dkong_live_state_matches_definition():
    game = load_game(DKONG_TOML)
    reads, _ = game.read_specs()
    with MameBridge(game.mame_set, inputs=game.inputs) as bridge:
        s = game.start
        bridge.step("noop", s.boot_frames)
        bridge.step("coin", s.coin_frames)
        bridge.step("noop", s.coin_gap_frames)
        bridge.step("start", s.start_frames)
        values, _, _ = bridge.step("noop", s.ready_frames, reads=reads)
        state = game.decode_state(values)

        assert state["mode"] == 3
        assert state["step"] == 0x0C
        assert state["mario_alive"] == 1
        assert state["lives"] == 3
        assert state["level"] == 1
        assert state["screen"] == 1
        assert state["score"] == 0
        assert state["bonus_left"] > 0
        assert state["barrel_0_status"] <= 2
        x0 = state["mario_x"]
        y0 = state["mario_y"]

        # Moving right increases Mario's X.
        values, _, _ = bridge.step("right", 40, reads=reads)
        moved = game.decode_state(values)
        assert moved["mario_x"] > x0
        assert moved["mario_y"] == y0

        # Jumping makes Y smaller (screen Y grows downward).
        values, _, _ = bridge.step("jump", 8, reads=reads)
        jumped = game.decode_state(values)
        assert jumped["mario_jumping"] == 1
        assert jumped["mario_y"] < y0
