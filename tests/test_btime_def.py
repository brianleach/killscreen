import os
from pathlib import Path

import pytest

from killscreen.env import KillscreenEnv
from killscreen.game import load_game

BTIME_TOML = Path(__file__).resolve().parents[1] / "games" / "btime.toml"

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


def test_btime_definition_loads():
    game = load_game(BTIME_TOML)
    assert game.mame_set == "btime"
    assert game.screen_rotation == 270
    assert game.action_names() == ["noop", "up", "down", "left", "right", "pepper"]
    assert game.done[0].field == "lives"
    keys = set(game.state_keys())
    for expected in ("score", "lives", "level", "stage", "pepper", "pieces_done", "food_timer"):
        assert expected in keys
    for expected in ("piece_0_kind", "piece_35_y", "enemy_5_peppered", "map_left_0_c1"):
        assert expected in keys


def test_btime_lives_count_the_one_in_play():
    lives = load_game(BTIME_TOML).ram["lives"]
    # The game holds the lives left over and goes below zero at the end.
    assert [lives.decode([raw]) for raw in (2, 1, 0, 0xFF)] == [3, 2, 1, 0]


def test_btime_map_columns_run_from_left_to_right():
    ram = load_game(BTIME_TOML).ram
    assert ram["map_left_2_c1"].address == 0x0421
    # The right half is stored mirrored.
    assert ram["map_right_2_c14"].address == 0x04A1
    assert ram["map_right_2_c8"].address == 0x04A7


@pytest.fixture(scope="module")
def env():
    e = KillscreenEnv("btime", sticky_action_prob=0.0, start_delay_max_frames=0)
    yield e
    e.close()


def _hold(env, action, steps):
    total = 0.0
    for _ in range(steps):
        _, reward, _, _, _ = env.step(env.game.action_names().index(action))
        total += reward
    return total, env.last_state


@needs_roms
def test_btime_starts_on_level_one(env):
    _, info = env.reset(seed=0)
    state = env.last_state
    assert (info["lives"], info["score"], info["level_display"]) == (3, 0, 1)
    assert (state["playing"], state["game_state"], state["stage"]) == (1, 0, 0)
    assert (state["pepper"], state["pieces_done"]) == (5, 0)
    assert (state["player_x"], state["player_y"]) == (120, 173)
    pieces = [
        (state[f"piece_{i}_kind"], state[f"piece_{i}_x"], state[f"piece_{i}_y"]) for i in range(20)
    ]
    # The left burger: top bun, lettuce, patty, bottom bun and the plate.
    assert pieces[:5] == [(1, 32, 72), (6, 32, 104), (4, 32, 152), (2, 32, 184), (15, 32, 232)]
    assert sum(kind == 15 for kind, _, _ in pieces) == 4
    assert {state[f"piece_{i}_kind"] for i in range(20, 36)} == {0}


@needs_roms
def test_btime_walking_over_a_bun_drops_it_on_the_plate(env):
    env.reset(seed=0)
    # Left along the ground floor, over the bottom bun of the second burger.
    reward, state = _hold(env, "left", 26)
    assert state["player_x"] < 80 and state["player_y"] == 173
    assert (state["piece_8_kind"], state["piece_8_state"]) == (2, 15)
    assert state["pieces_done"] == 1
    assert (reward, state["score"]) == (50.0, 50)


@needs_roms
def test_btime_map_says_where_the_ladders_are(env):
    env.reset(seed=0)
    state = env.last_state
    # The chef's square, row (173 - 29) // 16 and column (120 + 8) // 16: a floor and a ladder.
    assert state["map_right_9_c8"] not in (0, 1, 2, 5, 6, 7, 9, 10, 11)
    _, state = _hold(env, "up", 5)
    assert state["player_y"] < 173


@needs_roms
def test_btime_pepper_is_thrown_once_a_press(env):
    env.reset(seed=0)
    _, state = _hold(env, "pepper", 3)
    assert state["pepper"] == 4
    assert state["spray"] > 0
    _, state = _hold(env, "pepper", 9)
    assert (state["pepper"], state["spray"]) == (4, 0)


@needs_roms
def test_btime_games_end_when_the_last_life_is_lost(env):
    for _ in range(2):  # the second game starts from a reset after a game over
        env.reset(seed=0)
        assert env.last_state["lives"] == 3
        lives = [3]
        for _ in range(3000):
            _, reward, terminated, _, info = env.step(0)
            if info["lives"] != lives[-1]:
                lives.append(info["lives"])
                assert reward == -500.0
            if terminated:
                break
        assert terminated
        assert lives == [3, 2, 1, 0]
