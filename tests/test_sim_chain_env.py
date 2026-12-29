"""Synthetic tests for full-game simulator episodes across levels.

All boards here are made up; no real maze board, state file or route is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("killscreen_sim")

from killscreen.pacman_lives import LOST  # noqa: E402
from killscreen.sim_chain_env import SimChainEnv  # noqa: E402
from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.sim_lives import SimPacmanLives  # noqa: E402


def _one_dot_board(*, kill: bool = False) -> dict:
    width, height = 28, 31
    tiles = ["wall"] * (width * height)

    def put(rows: list[str], col: int, row: int, tile: str) -> None:
        rows[row * width + col] = tile

    for col in (4, 5, 6):
        put(tiles, col, 5, "floor")
    put(tiles, 6, 5, "dot")
    for row in range(14, 17):
        for col in range(12, 16):
            put(tiles, col, row, "house")
    put(tiles, 14, 13, "door")
    put(tiles, 14, 12, "floor")

    def pix(col: int, row: int) -> list[int]:
        return [(col + 2) * 8 + 4, (row + 1) * 8 + 4]

    board = {
        "width": width,
        "height": height,
        "tiles": tiles,
        "tile_x_offset": -2,
        "tile_y_offset": -1,
        "pacman_start": pix(5, 5),
        "ghost_starts": [pix(14, 12), pix(14, 15), pix(12, 15), pix(15, 15)],
        "ghost_house": {"door": [14, 13], "exit": [14, 12], "min": [12, 14], "max": [15, 16]},
        "tunnel": {"row": 14, "left_col": 0, "right_col": 27, "offscreen_pixels": 32},
        "no_up_tiles": [],
        "scatter_targets": [[0, 0], [27, 0], [0, 30], [27, 30]],
    }
    if kill:
        kill_tiles = list(tiles)
        put(kill_tiles, 5, 5, "dot")
        put(kill_tiles, 6, 5, "floor")
        board["kill_screen_tiles"] = kill_tiles
    return board


@pytest.fixture
def board_path(tmp_path: Path) -> Path:
    path = tmp_path / "one_dot.json"
    path.write_text(json.dumps(_one_dot_board()))
    return path


def _env(board_path: Path, level: int, **kwargs) -> SimPacmanEnv:
    defaults = {
        "sticky_action_prob": 0.0,
        "start_delay_max_frames": 0,
        "frame_skip": 4,
        "obs_mode": "maze_turns",
        "end_on_level_clear": False,
    }
    return SimPacmanEnv(board_path, level=level, **(defaults | kwargs))


def test_sim_env_continues_through_level_clear_and_intermission(board_path: Path) -> None:
    env = _env(board_path, level=2, obs_mode="maze")
    try:
        obs, info = env.reset(seed=1)
        assert info["level_display"] == 2
        substates: list[int] = []
        total_reward = 0.0
        for _ in range(400):
            obs, reward, terminated, truncated, info = env.step(3)
            assert not terminated and not truncated
            assert env.observation_space.contains(obs)
            assert np.isfinite(obs).all()
            substates.append(info["level_substate"])
            total_reward += reward
            if info["level_display"] == 3 and info["level_substate"] == 3:
                break
        assert info["level_display"] == 3
        assert info["dots_remaining"] == 1
        assert info["lives"] == 3
        assert info["score"] == 10
        # Level 2 clears into the first intermission before level 3 starts.
        assert 32 in substates
        assert total_reward == pytest.approx(510.0)
        assert all(isinstance(info[k], int) for k in ("frame", "fruit_active", "fruit_value"))
    finally:
        env.close()


def test_sim_chain_env_continues_and_counts_levels(board_path: Path) -> None:
    inner = _env(board_path, level=1, end_on_level_clear=True)
    env = SimChainEnv(inner)
    try:
        assert inner.end_on_level_clear is False
        obs, info = env.reset(seed=2)
        assert info["level_display"] == 1
        assert (info["levels_cleared"], info["lives_lost"]) == (0, 0)
        obs, reward, terminated, truncated, info = env.step(3)
        assert not terminated and not truncated
        assert reward == pytest.approx(10.0)
        assert info["level_display"] == 2
        assert (info["levels_cleared"], info["lives_lost"]) == (1, 0)
        assert info["score"] == 10
        obs, reward, terminated, truncated, info = env.step(3)
        assert not terminated and not truncated
        assert info["level_display"] == 3
        assert info["levels_cleared"] == 2
        assert info["score"] == 20
    finally:
        env.close()

    stop = SimChainEnv(_env(board_path, level=1), stop_at_level=2)
    try:
        stop.reset(seed=2)
        _, _, terminated, _, info = stop.step(3)
        assert terminated
        assert info["level_display"] == 2
    finally:
        stop.close()


def test_sim_pacman_lives_compatibility_options(board_path: Path) -> None:
    ending = SimPacmanLives(_env(board_path, level=1), 0.0)
    try:
        ending.reset(seed=1)
        _, reward, terminated, _, info = ending.step(3)
        assert terminated
        assert reward == pytest.approx(10.0)
        assert info["level_display"] == 1
    finally:
        ending.close()

    continuing = SimPacmanLives(_env(board_path, level=1), 0.0, end_on_clear=False)
    try:
        continuing.reset(seed=1)
        _, reward, terminated, _, info = continuing.step(3)
        assert not terminated
        assert reward == pytest.approx(10.0)
        assert info["level_display"] == 2
    finally:
        continuing.close()


def test_sim_chain_env_reaches_level_256_without_routes(board_path: Path) -> None:
    env = SimChainEnv(_env(board_path, level=1, obs_mode="maze"), stop_at_level=256)
    try:
        obs, info = env.reset(seed=3)
        steps = 0
        while steps < 400:
            obs, _, terminated, truncated, info = env.step(3)
            steps += 1
            if terminated or truncated:
                break
        assert terminated and not truncated
        assert info["level_display"] == 256
        assert info["levels_cleared"] == 255
        assert info["score"] == 2550
        assert info["lives"] == 3
        assert env.observation_space.contains(obs)
        assert np.isfinite(obs).all()
    finally:
        env.close()


def test_sim_chain_env_death_respawn_and_save_load(board_path: Path) -> None:
    inner = _env(board_path, level=21, obs_mode="maze")
    env = SimChainEnv(inner)
    try:
        env.reset(seed=4)
        raw = json.loads(inner._sim.state_json())
        raw["ghosts"][0]["x"] = raw["pacman"]["x"]
        raw["ghosts"][0]["y"] = raw["pacman"]["y"]
        raw["ghosts"][0]["in_house"] = False
        raw["ghosts"][0]["status"] = "Alive"
        raw["ghosts"][0]["frightened"] = False
        raw["ghosts"][0]["pending_eyes"] = False
        inner._bridge._state_path("doom").write_text(json.dumps(raw))

        env.reset(options={"state": "doom", "frames": 0})
        _, reward, terminated, truncated, info = env.step(0)
        assert not terminated and not truncated
        assert reward == pytest.approx(LOST)
        assert info["lives"] == 2
        assert info["lives_lost"] == 1
        assert info["level_display"] == 21
        assert env.last_state["death_flag"] == 0

        env.save_state("after_death")
        saved = env.last_state
        _, _, _, _, info = env.step(3)
        assert info["level_display"] == 22
        assert info["levels_cleared"] == 1
        _, info = env.reset(options={"state": "after_death", "frames": 0})
        assert env.last_state == saved
        assert info["level_display"] == 21
        assert info["lives"] == 2
        assert (info["levels_cleared"], info["lives_lost"]) == (0, 0)

        raw["lives"] = 1
        inner._bridge._state_path("last_life").write_text(json.dumps(raw))
        env.reset(options={"state": "last_life", "frames": 0})
        _, reward, terminated, _, info = env.step(0)
        assert terminated
        assert reward == pytest.approx(LOST)
        assert info["lives_lost"] == 1
    finally:
        env.close()


def test_sim_chain_env_practice_start_resumes_saved_board(tmp_path: Path) -> None:
    board = _one_dot_board()
    board["tiles"][5 * 28 + 4] = "dot"
    path = tmp_path / "two_dots.json"
    path.write_text(json.dumps(board))
    here = Path(__file__).resolve().parents[1]
    game = (here / "games" / "pacman.toml").read_text()
    game = game.replace("save_at = [80, 50, 30, 20, 10]", "save_at = [1]")
    toml = tmp_path / "pacman.toml"
    toml.write_text(game)
    env = SimChainEnv(
        SimPacmanEnv(
            path,
            level=1,
            sticky_action_prob=0.0,
            start_delay_max_frames=0,
            obs_mode="maze",
            practice_prob=1.0,
            game=toml,
        )
    )
    try:
        _, info = env.reset(seed=0)
        assert (info["practice_start"], info["dots_remaining"]) == (0, 2)
        for _ in range(5):
            _, _, _, _, info = env.step(3)
            if info["dots_remaining"] == 1:
                break
        assert info["dots_remaining"] == 1
        obs, info = env.reset()
        assert info["practice_start"] == 1
        assert info["dots_remaining"] == 1
        assert info["level_display"] == 1
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_sim_env_kill_screen_tiles_refresh_and_save_load(tmp_path: Path) -> None:
    board = _one_dot_board(kill=True)
    path = tmp_path / "kill.json"
    path.write_text(json.dumps(board))
    env = _env(path, level=255, obs_mode="maze")
    try:
        obs, info = env.reset(seed=5)
        assert info["level_display"] == 255
        assert env._current_tiles[5 * 28 + 5] == "floor"
        for _ in range(400):
            obs, _, terminated, truncated, info = env.step(3)
            assert not terminated and not truncated
            if info["level_display"] == 256 and info["level_substate"] == 3:
                break
        assert info["level_display"] == 256
        assert env._current_tiles == board["kill_screen_tiles"]
        vram = env._vram_bytes(env.last_state)
        assert vram[5 * 32 + 5 + 1] == 0x10
        assert vram[6 * 32 + 5 + 1] == 0x40
        assert np.isfinite(obs).all()

        env.save_state("kill")
        saved = env.last_state
        env.step(0)
        _, info = env.reset(options={"state": "kill", "frames": 0})
        assert env.last_state == saved
        assert env._current_tiles == board["kill_screen_tiles"]
        assert info["level_display"] == 256

        env.reset(seed=5)
        assert env._current_tiles == board["tiles"]
    finally:
        env.close()


def test_sim_env_can_start_at_level_256(tmp_path: Path) -> None:
    board = _one_dot_board(kill=True)
    path = tmp_path / "kill_start.json"
    path.write_text(json.dumps(board))
    env = _env(path, level=256, obs_mode="maze")
    try:
        obs, info = env.reset(seed=7)
        assert info["level_display"] == 256
        assert info["dots_remaining"] == 1
        assert env._current_tiles == board["kill_screen_tiles"]
        assert env.observation_space.contains(obs)
        assert np.isfinite(obs).all()
        env.save_state("start")
        saved = env.last_state
        env.step(0)
        _, info = env.reset(options={"state": "start", "frames": 0})
        assert env.last_state == saved
        assert env._current_tiles == board["kill_screen_tiles"]
        assert info["level_display"] == 256
    finally:
        env.close()


def test_sim_env_info_exposes_fruit_fields(tmp_path: Path) -> None:
    board = _one_dot_board()
    path = tmp_path / "fruit.json"
    path.write_text(json.dumps(board))
    env = _env(path, level=21, obs_mode="maze")
    try:
        env.reset(seed=6)
        raw = json.loads(env._sim.state_json())
        raw["fruit_active"] = True
        raw["fruit_timer"] = 12
        raw["fruit_value"] = 5000
        raw["fruit_spawned"] = 1
        env._bridge._state_path("fruit").write_text(json.dumps(raw))
        _, info = env.reset(options={"state": "fruit", "frames": 0})
        assert info["fruit_active"] == 1
        assert info["fruit_value"] == 5000
        assert info["level_clear_age"] == 0
        assert all(not isinstance(v, (dict, list)) for v in info.values())
    finally:
        env.close()


def test_sim_chain_env_seeded_sticky_rollout_is_deterministic(board_path: Path) -> None:
    def run() -> list[tuple[dict, dict]]:
        env = SimChainEnv(
            _env(
                board_path,
                level=1,
                sticky_action_prob=0.25,
                start_delay_max_frames=8,
                obs_mode="maze",
            )
        )
        try:
            env.reset(seed=11)
            rows = []
            for action in [0, 3, 1, 4, 2, 0, 3, 3, 2, 1] * 2:
                _, _, _, _, info = env.step(action)
                rows.append((info, env.last_state))
            return rows
        finally:
            env.close()

    assert run() == run()
