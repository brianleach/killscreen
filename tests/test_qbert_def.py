import os
from pathlib import Path

import pytest

from killscreen.env import KillscreenEnv, _field_max
from killscreen.game import BlankRom, FieldSpec, load_game

QBERT_TOML = Path(__file__).resolve().parents[1] / "games" / "qbert.toml"

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


def test_qbert_definition_loads():
    game = load_game(QBERT_TOML)
    assert game.mame_set == "qbert"
    assert game.screen_rotation == 270
    assert game.action_names() == ["noop", "up_right", "down_right", "down_left", "up_left"]
    assert game.blank_roms == (BlankRom("votrsc01a", "sc01a.bin", 512),)
    assert game.done[0].field == "lives"
    keys = set(game.state_keys())
    for expected in ("score", "lives", "level", "qbert_row", "cube_0_color", "cube_27_color"):
        assert expected in keys
    for expected in ("disc_right_6_pos", "disc_left_0_pos", "enemy_0_active", "enemy_9_kind"):
        assert expected in keys


def test_qbert_enemy_kinds_leave_out_the_other_bits():
    kind = load_game(QBERT_TOML).ram["enemy_3_kind"]
    assert kind.address == 0x0D70 + 3 * 22 + 0x0A
    # Red ball, the two side walkers, Slick or Sam, and Coily hopping up off the edge.
    assert [kind.decode([raw]) for raw in (0x20, 0x25, 0x27, 0x41, 0x60, 0x78)] == [
        16,
        18,
        19,
        32,
        48,
        48,
    ]


def test_masked_fields_scale_to_the_bits_kept():
    ram = load_game(QBERT_TOML).ram
    assert _field_max(ram["enemy_3_kind"]) == 0x73
    assert _field_max(ram["frozen"]) == 1
    assert _field_max(FieldSpec(0, 1, mask=0x0C, complement=5)) == 5


@pytest.fixture(scope="module")
def env():
    e = KillscreenEnv("qbert", sticky_action_prob=0.0, start_delay_max_frames=0)
    yield e
    e.close()


def _hop(env, action):
    """Hop once, and wait until Q*bert can hop again."""
    env.step(env.game.action_names().index(action))
    total = 0.0
    for _ in range(9):
        _, reward, _, _, info = env.step(0)
        total += reward
    return total, info


@needs_roms
def test_qbert_hops_change_cubes_and_score(env):
    _, info = env.reset(seed=0)
    state = env.last_state
    assert (info["lives"], info["score"], info["level_display"]) == (3, 0, 1)
    assert (state["shown_level"], state["shown_round"]) == (1, 1)
    assert (state["qbert_row"], state["qbert_col"], state["qbert_timer"]) == (1, 1, 16)
    assert (state["attract"], state["intro"], state["on_disc"]) == (0, 0, 0)
    assert [i for i in range(7) if state[f"disc_right_{i}_pos"]] == [4]
    assert [i for i in range(7) if state[f"disc_left_{i}_pos"]] == [4]
    colors = [f"cube_{i}_color" for i in range(28)]
    assert {state[c] for c in colors} == {state["color_start"]}

    reward, info = _hop(env, "down_left")
    state = env.last_state
    assert (state["qbert_row"], state["qbert_col"]) == (2, 2)
    assert (reward, info["score"], state["cubes_left"]) == (25.0, 25, 27)
    assert [c for c in colors if state[c] == state["color_target"]] == ["cube_2_color"]

    _hop(env, "down_right")
    state = env.last_state
    assert (state["qbert_row"], state["qbert_col"]) == (3, 2)
    assert state["cube_4_color"] == state["color_target"]


@needs_roms
def test_qbert_games_end_when_the_last_life_is_lost(env):
    for _ in range(2):  # the second game starts from a reset after a game over
        env.reset(seed=0)
        assert env.last_state["lives"] == 3
        lives = [3]
        up = env.game.action_names().index("up_left")
        for _ in range(400):
            _, reward, terminated, _, info = env.step(up)
            if info["lives"] != lives[-1]:
                lives.append(info["lives"])
                assert reward == -500.0
            if terminated:
                break
        assert terminated
        assert lives == [3, 2, 1, 0]
