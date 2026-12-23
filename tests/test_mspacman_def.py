import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from killscreen.env import KillscreenEnv
from killscreen.game import load_game
from killscreen.maze import Maze

MSPACMAN_TOML = Path(__file__).resolve().parents[1] / "games" / "mspacman.toml"

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


def test_mspacman_definition_loads():
    game = load_game(MSPACMAN_TOML)
    assert game.mame_set == "mspacman"
    assert game.screen_rotation == 90
    assert game.action_names() == ["noop", "up", "down", "left", "right"]
    assert [g.name for g in game.ghosts] == ["blinky", "pinky", "inky", "clyde"]
    assert game.done[0].field == "lives"
    keys = set(game.state_keys())
    for expected in ("score", "lives", "level", "dots_remaining", "pacman_x", "fruit", "fruit_x"):
        assert expected in keys


def test_mspacman_knows_when_the_machine_restarts():
    (restarted,) = load_game(MSPACMAN_TOML).broken
    assert not restarted.is_done({"game_state": 3})
    # The first value seen in the memory test after the restart.
    assert restarted.is_done({"game_state": 15})


def test_mspacman_dot_totals_follow_the_mazes():
    total = load_game(MSPACMAN_TOML).ram["dots_remaining"].complement
    mazes = [total.at(level) for level in range(29)]
    assert mazes[:13] == [224] * 2 + [244] * 3 + [242] * 4 + [238] * 4
    assert mazes[13:] == ([242] * 4 + [238] * 4) * 2


@pytest.fixture(scope="module")
def env():
    e = KillscreenEnv(
        "mspacman",
        obs_mode="maze",
        render_mode="rgb_array",
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
    )
    yield e
    e.close()


@needs_roms
def test_mspacman_starts_ready_to_play(env):
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    state = env.last_state
    assert (state["game_state"], state["level_substate"], state["credits"]) == (3, 3, 0)
    assert (info["lives"], info["score"], info["level_display"]) == (3, 0, 1)
    assert (info["dots_eaten"], info["dots_remaining"], state["fruit"]) == (0, 224, 0)
    maze = Maze(env.game, env.last_vram)
    assert len(maze.dots) == 224
    assert set(maze.distances(maze.dots)) == set(maze.next)
    tunnels = [row for row in range(31) if maze.next.get((0, row), {}).get("right") == (27, row)]
    assert tunnels == [8, 17]


@needs_roms
def test_mspacman_eats_dots_and_is_drawn_where_the_ram_says(env):
    env.reset(seed=0)
    left = env.game.action_names().index("left")
    total = 0.0
    for _ in range(10):
        _, reward, _, _, info = env.step(left)
        total += reward
    state = env.last_state
    assert info["dots_eaten"] > 0
    assert total == info["score"] == 10 * info["dots_eaten"]
    assert info["dots_remaining"] == 224 - info["dots_eaten"]
    row, col = state["pacman_y"] + 16, 240 - state["pacman_x"]
    around = env.render()[row - 6 : row + 6, col - 6 : col + 6].reshape(-1, 3)
    assert Counter(map(tuple, around.tolist()))[255, 255, 0] > 60


@needs_roms
def test_mspacman_games_end_when_the_last_life_is_lost(env):
    env.reset(seed=0)
    lives = [3]
    for _ in range(4000):
        _, reward, terminated, _, info = env.step(0)
        if info["lives"] != lives[-1]:
            lives.append(info["lives"])
            assert reward == -200.0
        if terminated:
            break
    assert lives == [3, 2, 1, 0]
    assert terminated


@needs_roms
def test_a_broken_machine_ends_the_episode_on_the_step_before(tmp_path):
    # Play does not reach the restart, so a lost life stands in for it.
    path = tmp_path / "mspacman.toml"
    restart = 'field = "game_state"\nop = "!="\nvalue = 3'
    lost_life = 'field = "lives"\nop = "<"\nvalue = 3'
    path.write_text(MSPACMAN_TOML.read_text().replace(restart, lost_life))
    assert load_game(path).broken[0].field == "lives"
    e = KillscreenEnv(path, obs_mode="pixels+ram", sticky_action_prob=0.0, start_delay_max_frames=0)
    try:
        obs, _ = e.reset(seed=0)
        for _ in range(2000):
            before = obs
            obs, reward, terminated, _, info = e.step(0)
            if terminated:
                break
        assert terminated
        assert (reward, info["lives"], e.last_state["lives"]) == (0.0, 3, 3)
        assert all(np.array_equal(obs[key], before[key]) for key in obs)
    finally:
        e.close()
