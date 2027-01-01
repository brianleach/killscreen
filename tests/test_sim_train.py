"""Synthetic tests for simulator save/load, near-death starts and PPO training.

All boards here are made up; no real maze board, state file or route is committed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("killscreen_sim")
import killscreen_sim  # noqa: E402
from gymnasium.utils.env_checker import check_env  # noqa: E402

from killscreen.pacman_lives import PacmanLives  # noqa: E402
from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.sim_lives import SimPacmanLives  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
SIM_CLASS = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)


def _one_dot_board() -> dict:
    """One dot one step to the left of the start, so each level clears in one step."""
    board = _corridor_board()
    width = board["width"]
    tiles = board["tiles"]
    for index, tile in enumerate(tiles):
        if tile in ("dot", "energizer"):
            tiles[index] = "wall"
    tiles[5 * width + 5] = "floor"
    tiles[5 * width + 6] = "dot"
    return board


def _write_sim_route(folder: Path, board: dict, level: int) -> None:
    from killscreen.sim_planner import FEATURE_KEYS

    keys = [key for key, _ in FEATURE_KEYS] + ["level_substate", "death_flag"]
    sim = SIM_CLASS(json.dumps(board), level)
    raw = json.loads(sim.state_json())
    row = {
        "pacman_x": int(raw["pacman"]["x"]),
        "pacman_y": int(raw["pacman"]["y"]),
        "dots_eaten": int(raw["dots_eaten"]),
        "mode_timer": int(raw["mode_timer"]),
        "level_substate": int(raw["level_substate"]),
        "death_flag": int(raw["death_flag"]),
    }
    for index, name in enumerate(("blinky", "pinky", "inky", "clyde")):
        ghost = raw["ghosts"][index]
        row[f"{name}_x"] = int(ghost["x"])
        row[f"{name}_y"] = int(ghost["y"])
        row[f"{name}_state"] = 0 if ghost.get("status", "Alive") == "Alive" else 1
        row[f"{name}_frightened"] = int(bool(ghost.get("frightened", False)))
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "keys.npy", np.array(keys, dtype=object))
    np.save(folder / "states.npy", np.array([[row[key] for key in keys]], dtype=np.int64))
    np.save(folder / "actions.npy", np.array([3], dtype=np.int64))


def _corridor_board() -> dict:
    """A made-up 28x31 lattice of one-tile corridors with a small ghost house."""
    width, height = 28, 31
    tiles = ["wall"] * (width * height)

    def put(col: int, row: int, tile: str) -> None:
        if 0 <= col < width and 0 <= row < height:
            tiles[row * width + col] = tile

    for row in (5, 9, 13, 17, 21, 25):
        for col in range(2, 26):
            put(col, row, "dot")
    for col in (4, 9, 14, 19, 23):
        for row in range(3, 28):
            put(col, row, "dot")
    for row in range(14, 17):
        for col in range(12, 16):
            put(col, row, "house")
    put(14, 13, "door")
    put(14, 12, "floor")
    for col, row in ((4, 5), (23, 5), (4, 25), (23, 25)):
        put(col, row, "energizer")

    def pix(col: int, row: int) -> list[int]:
        return [(col + 2) * 8 + 4, (row + 1) * 8 + 4]

    return {
        "width": width,
        "height": height,
        "tiles": tiles,
        "tile_x_offset": -2,
        "tile_y_offset": -1,
        "pacman_start": pix(5, 5),
        "ghost_starts": [pix(14, 12), pix(14, 15), pix(12, 15), pix(15, 15)],
        "ghost_house": {"door": [14, 13], "exit": [14, 12], "min": [12, 14], "max": [15, 16]},
        "tunnel": {"row": 17, "left_col": 0, "right_col": 27, "offscreen_pixels": 32},
        "no_up_tiles": [],
        "scatter_targets": [[0, 0], [27, 0], [0, 30], [27, 30]],
    }


@pytest.fixture
def board_path(tmp_path: Path) -> Path:
    path = tmp_path / "board.json"
    path.write_text(json.dumps(_corridor_board()))
    return path


def test_sim_env_passes_gymnasium_checker_and_has_spaces(board_path: Path) -> None:
    env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.25,
        start_delay_max_frames=0,
        obs_mode="maze_turns",
    )
    try:
        check_env(env, skip_render_check=True)
        obs, info = env.reset(seed=1)
        assert env.observation_space.contains(obs)
        assert env.action_space.contains(0)
        assert obs.shape == (150,)
        assert info["level_display"] == 21
        assert info["practice_start"] == 0
    finally:
        env.close()


def test_the_simulator_fills_the_search_view(board_path: Path) -> None:
    from killscreen.sim_eval import env_config_from_meta

    view = "maze_turns_actions_history_buffer_search"
    env = SimPacmanEnv(board_path, level=21, obs_mode=view)
    try:
        obs, _ = env.reset(seed=1)
        assert obs.shape == env.observation_space.shape == (3902,)
        meta = {"obs_mode": view, "obs_shape": list(obs.shape)}
        assert env_config_from_meta(meta)["obs_mode"] == view
    finally:
        env.close()


def test_sim_env_maze_turns_actions_view_and_action_state(board_path: Path) -> None:
    from killscreen.pacman_turns import turns_feature_count
    from killscreen.pacman_turns_actions import (
        ACTIONS,
        CORNER,
        DESIRED,
        OVERRIDE,
        PAUSE,
        turns_actions_feature_count,
    )

    env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze_turns_actions",
    )
    base_env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze_turns",
    )
    try:
        check_env(env, skip_render_check=True)
        size = turns_actions_feature_count(env.game)
        start = turns_feature_count(env.game)
        assert env.observation_space.shape == (size,)
        obs, _ = env.reset(seed=1)
        base, _ = base_env.reset(seed=1)
        assert env.observation_space.contains(obs)
        assert obs.shape == (size,)
        assert np.array_equal(obs[:start], base)
        assert obs[start : start + DESIRED].tolist() == [1, 0, 0, 0, 0]
        assert obs[start + DESIRED : start + DESIRED + ACTIONS].tolist() == [1, 0, 0, 0, 0]
        at = start + DESIRED + 2 * ACTIONS
        assert obs[at : at + OVERRIDE + PAUSE].tolist() == [0.0, 0.0]
        at += OVERRIDE + PAUSE
        assert obs[at : at + CORNER].tolist() == [1, 0, 0, 0, 0]

        obs, *_ = env.step(3)
        base, *_ = base_env.step(3)
        assert np.array_equal(obs[:start], base)
        at = start + DESIRED
        assert obs[at : at + ACTIONS].tolist() == [0, 0, 0, 1, 0]
        at += ACTIONS
        assert obs[at : at + ACTIONS].tolist() == [0, 0, 0, 1, 0]
        at += ACTIONS
        assert obs[at] == 0.0
        assert obs[start : start + DESIRED].tolist() == [0, 0, 0, 1, 0]

        env.sticky_action_prob = 1.0
        obs, *_ = env.step(4)
        at = start + DESIRED
        assert obs[at : at + ACTIONS].tolist() == [0, 0, 0, 0, 1]
        at += ACTIONS
        assert obs[at : at + ACTIONS].tolist() == [0, 0, 0, 1, 0]
        at += ACTIONS
        assert obs[at] == 1.0
        assert obs[start : start + DESIRED].tolist() == [0, 0, 0, 1, 0]
    finally:
        env.close()
        base_env.close()


def test_sim_env_maze_turns_actions_history_buffer_view(board_path: Path) -> None:
    from killscreen.pacman_turns_actions_history import turns_actions_history_feature_count
    from killscreen.pacman_turns_buffer import turns_actions_history_buffer_feature_count

    env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze_turns_actions_history_buffer",
    )
    base_env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze_turns_actions_history",
    )
    try:
        size = turns_actions_history_buffer_feature_count(env.game)
        base_size = turns_actions_history_feature_count(env.game)
        assert env.observation_space.shape == (size,)
        obs, _ = env.reset(seed=1)
        base, _ = base_env.reset(seed=1)
        assert env.observation_space.contains(obs)
        assert obs.shape == (size,)
        assert np.array_equal(obs[:base_size], base)
        obs, *_ = env.step(3)
        base, *_ = base_env.step(3)
        assert np.array_equal(obs[:base_size], base)
        assert np.isfinite(obs).all()
    finally:
        env.close()
        base_env.close()


def test_train_sim_rl_meta_for_maze_turns_actions(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "train_sim_rl", HERE / "scripts" / "train_sim_rl.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.parser().parse_args(
        ["--obs-mode", "maze_turns_actions", "--out-dir", str(tmp_path)]
    )
    meta = module.run_meta(args)
    assert meta["obs_mode"] == "maze_turns_actions"
    assert meta["obs_shape"] == [172]


def test_seeded_rollout_and_restore_replay_match(board_path: Path) -> None:
    env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    try:
        env.reset(seed=4)
        for _ in range(8):
            env.step(3)
        env.save_state("mid")
        saved_json = env._bridge._state_path("mid").read_text()
        saved_state = env.last_state
        actions = [1, 1, 3, 2, 2, 4, 4, 0] * 4
        expected = []
        for action in actions:
            env.step(action)
            expected.append(env.last_state)
        env.reset(options={"state": "mid", "frames": 0})
        assert env.last_state == saved_state
        assert env._sim.state()["frame"] == json.loads(saved_json)["frame"]
        for action, want in zip(actions, expected, strict=True):
            env.step(action)
            assert env.last_state == want
    finally:
        env.close()


def test_reset_from_saved_state_advances_requested_frames(board_path: Path) -> None:
    env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    try:
        env.reset(seed=3)
        for _ in range(4):
            env.step(3)
        env.save_state("here")
        text = env._bridge._state_path("here").read_text()
        direct = SIM_CLASS.from_json(env.board_json, text)
        direct.step(0, 1)
        env.reset(options={"state": "here", "frames": 1})
        assert env.last_state["pacman_x"] == int(direct.state()["pacman"]["x"])
        assert env.last_state["pacman_y"] == int(direct.state()["pacman"]["y"])
        assert env.last_state["dots_eaten"] == int(direct.state()["dots_eaten"])
        assert env.last_state["lives"] == int(direct.state()["lives"])
    finally:
        env.close()


def test_practice_start_resumes_a_saved_board(board_path: Path, tmp_path: Path) -> None:
    game = (HERE / "games" / "pacman.toml").read_text()
    game = game.replace("save_at = [80, 50, 30, 20, 10]", "save_at = [233, 230]")
    toml = tmp_path / "pacman.toml"
    toml.write_text(game)
    env = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
        practice_prob=1.0,
        game=toml,
    )
    try:
        _, info = env.reset(seed=0)
        assert (info["practice_start"], info["dots_remaining"]) == (0, 234)
        for _ in range(50):
            _, _, _, _, info = env.step(3)
            if info["dots_remaining"] <= 233:
                break
        assert info["dots_remaining"] <= 233
        obs, info = env.reset()
        assert info["practice_start"] == 1
        assert 230 <= info["dots_remaining"] <= 233
        assert info["game_state"] == 3
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_pacman_lives_wraps_sim_env_and_starts_near_deaths(board_path: Path) -> None:
    inner = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
    )
    env = PacmanLives(inner, start_prob=1.0)
    try:
        _, info = env.reset(seed=2)
        assert info["practice_start"] == 0
        terminated = False
        for _ in range(1000):
            _, _, terminated, truncated, info = env.step(0)
            if terminated or truncated:
                break
        assert terminated
        assert env.own > 0
        assert inner._bridge._state_path("own0").exists()
        own = env.own
        _, info = env.reset()
        assert info["practice_start"] == 1
        terminated = False
        for _ in range(1000):
            _, reward, terminated, truncated, info = env.step(0)
            if terminated or truncated:
                break
        assert terminated
        assert env.own == own
    finally:
        env.close()


def test_sim_pacman_lives_ends_episode_on_a_cleared_level(tmp_path: Path) -> None:
    board = _corridor_board()
    width = board["width"]
    tiles = board["tiles"]
    for index, tile in enumerate(tiles):
        if tile in ("dot", "energizer"):
            tiles[index] = "wall"
    tiles[5 * width + 5] = "floor"
    tiles[5 * width + 6] = "dot"
    path = tmp_path / "one_dot.json"
    path.write_text(json.dumps(board))
    env = SimPacmanLives(
        SimPacmanEnv(
            path,
            level=21,
            sticky_action_prob=0.0,
            start_delay_max_frames=0,
            obs_mode="maze",
            end_on_level_clear=True,
        ),
        start_prob=0.0,
    )
    try:
        env.reset(seed=1)
        for _ in range(20):
            _, reward, terminated, truncated, _ = env.step(3)
            if terminated or truncated:
                break
        assert terminated and not truncated
        assert reward == pytest.approx(10.0)
    finally:
        env.close()


def _write_policy(path: Path, obs_mode: str = "maze_turns", obs_dim: int = 150):
    from killscreen.ppo import ActorCritic, PPOConfig, _space_from_meta, save_checkpoint

    meta = {
        "game": "pacman",
        "obs_mode": obs_mode,
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [obs_dim],
        "ram_dim": 0,
        "n_actions": 5,
    }
    model = ActorCritic(_space_from_meta(meta), 5)
    save_checkpoint(str(path), model, PPOConfig(), meta=meta)
    return model


def test_record_sim_dagger_writes_synthetic_examples(board_path: Path, tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "record_sim_dagger", HERE / "scripts" / "record_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    row = module.record(
        7,
        board=str(board_path),
        route_dir=None,
        out=str(tmp_path / "examples"),
        policy=None,
        policy_share=0.0,
        paths=2,
        retries=0,
        tiles=6,
        steps=4,
        replan=1,
        route_candidates=1,
        danger_weight=0.0,
        sticky=0.0,
        delay=0,
        max_steps=5,
    )
    assert row["steps"] == 5 and row["policy_turns"] == 0
    folder = tmp_path / "examples" / "7"
    for name, shape in (
        ("actions", (5,)),
        ("scores", (5, 5)),
        ("states", (6, 8)),
        ("held", (5,)),
        ("maze_turns", (5, 150)),
        ("policy_played", (5,)),
    ):
        assert np.load(folder / f"{name}.npy").shape == shape
    assert len(np.load(folder / "keys.npy")) == 8


def test_record_sim_dagger_maze_turns_actions_and_prefix_policy(
    board_path: Path, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "record_sim_dagger", HERE / "scripts" / "record_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    policy = tmp_path / "base.pt"
    _write_policy(policy)
    row = module.record(
        11,
        board=str(board_path),
        route_dir=None,
        out=str(tmp_path / "examples"),
        policy=str(policy),
        policy_share=1.0,
        paths=2,
        retries=0,
        tiles=6,
        steps=4,
        replan=1,
        route_candidates=1,
        danger_weight=0.0,
        sticky=0.0,
        delay=0,
        max_steps=5,
        obs_mode="maze_turns_actions",
    )
    assert row["steps"] == 5
    folder = tmp_path / "examples" / "11"
    assert np.load(folder / "maze_turns_actions.npy").shape == (5, 172)
    assert not (folder / "maze_turns.npy").exists()
    wrong = tmp_path / "actions.pt"
    _write_policy(wrong, "maze_turns_actions", 172)
    with pytest.raises(ValueError, match="not maze_turns"):
        module.record(
            12,
            board=str(board_path),
            route_dir=None,
            out=str(tmp_path / "examples"),
            policy=str(wrong),
            policy_share=0.0,
            paths=2,
            retries=0,
            tiles=6,
            steps=4,
            replan=1,
            route_candidates=1,
            danger_weight=0.0,
            sticky=0.0,
            delay=0,
            max_steps=1,
        )


def test_record_sim_dagger_random_directions_plumbing(
    board_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    import killscreen.sim_env as sim_env

    spec = importlib.util.spec_from_file_location(
        "record_sim_dagger", HERE / "scripts" / "record_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = tmp_path / "random_directions.npy"
    np.save(table, np.array([0, 1, 2, 3], dtype=np.uint8))
    loaded = module.load_random_directions(table)
    assert np.array_equal(loaded, np.array([0, 1, 2, 3]))
    assert module.load_random_directions(None) is None
    captured = {}
    original = sim_env.SimPacmanEnv

    class Capture(original):
        def __init__(self, *args, **kwargs):
            captured["random_directions"] = kwargs.get("random_directions")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sim_env, "SimPacmanEnv", Capture)
    module.record(
        8,
        board=str(board_path),
        route_dir=None,
        out=str(tmp_path / "examples"),
        policy=None,
        policy_share=0.0,
        paths=2,
        retries=0,
        tiles=6,
        steps=4,
        replan=1,
        route_candidates=1,
        danger_weight=0.0,
        sticky=0.0,
        delay=0,
        max_steps=2,
        random_directions=loaded,
    )
    assert np.array_equal(captured["random_directions"], loaded)


def test_record_sim_dagger_rust_planner_plumbing(
    board_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    import killscreen.sim_planner_rust as rust_planner

    spec = importlib.util.spec_from_file_location(
        "record_sim_dagger", HERE / "scripts" / "record_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured = {}
    original = rust_planner.RustRoutePlanner

    class Capture(original):
        def __init__(self, *args, **kwargs):
            captured["planner"] = "rust"
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(rust_planner, "RustRoutePlanner", Capture)
    row = module.record(
        9,
        board=str(board_path),
        route_dir=None,
        out=str(tmp_path / "examples"),
        policy=None,
        policy_share=0.0,
        paths=2,
        retries=0,
        tiles=6,
        steps=4,
        replan=1,
        route_candidates=1,
        danger_weight=0.0,
        sticky=0.0,
        delay=0,
        max_steps=2,
        planner="rust",
    )
    assert captured["planner"] == "rust"
    assert row["steps"] == 2


def test_record_sim_dagger_chain_switches_routes_and_saves_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    import killscreen.sim_planner_rust as rust_planner

    board = _one_dot_board()
    board_path = tmp_path / "one_dot.json"
    board_path.write_text(json.dumps(board))
    root = tmp_path / "sim_routes"
    _write_sim_route(root / "L1", board, 1)
    _write_sim_route(root / "L2", board, 2)
    spec = importlib.util.spec_from_file_location(
        "record_sim_dagger", HERE / "scripts" / "record_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    captured: list[str] = []
    original = rust_planner.RustRoutePlanner

    class Capture(original):
        def __init__(self, env, route_dir, board, **kwargs):
            captured.append(str(route_dir))
            super().__init__(env, route_dir, board, **kwargs)

    monkeypatch.setattr(rust_planner, "RustRoutePlanner", Capture)
    row = module.record(
        7,
        board=str(board_path),
        route_dir=str(tmp_path / "unused_l21"),
        out=str(tmp_path / "examples"),
        policy=None,
        policy_share=0.0,
        paths=1,
        retries=0,
        tiles=2,
        steps=1,
        replan=1,
        route_candidates=1,
        danger_weight=0.0,
        sticky=0.0,
        delay=0,
        max_steps=10,
        planner="rust",
        obs_mode="maze_turns_actions_history",
        chain=True,
        start_level=1,
        stop_level=3,
        routes_root=root,
    )
    assert captured == [str(root / "L1"), str(root / "L2")]
    assert row["steps"] == 2
    assert row["cleared"] is True
    assert row["reached_stop"] is True
    assert row["highest_level"] == 3
    assert row["levels_cleared"] == 2
    assert row["lives_lost"] == 0
    assert row["score"] == 20
    folder = tmp_path / "examples" / "7"
    assert np.load(folder / "actions.npy").tolist() == [3, 3]
    assert np.load(folder / "live.npy").tolist() == [True, True]
    assert np.load(folder / "levels.npy").tolist() == [0, 1]
    states = np.load(folder / "states.npy")
    assert states.shape == (3, 8)
    assert states[:, 0].tolist() == [0, 1, 2]
    assert np.load(folder / "maze_turns_actions_history.npy").shape == (2, 280)
    assert np.load(folder / "scores.npy").shape == (2, 5)
    assert np.load(folder / "policy_played.npy").shape == (2,)
    assert np.load(folder / "held.npy").shape == (2,)
    assert len(np.load(folder / "keys.npy")) == 8

    train_spec = importlib.util.spec_from_file_location(
        "train_sim_dagger", HERE / "scripts" / "train_sim_dagger.py"
    )
    train_module = importlib.util.module_from_spec(train_spec)
    train_spec.loader.exec_module(train_module)
    data = train_module.load_rows(
        [tmp_path / "examples"],
        obs_mode="maze_turns_actions_history",
        death_window=60,
    )
    assert data["actions"].tolist() == [3, 3]
    assert data["live"].tolist() == [True, True]
    assert data["levels"].tolist() == [0, 1]
    assert data["obs"].shape == (2, 280)


def test_record_sim_dagger_chain_cli_wiring_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import Future

    spec = importlib.util.spec_from_file_location(
        "record_sim_dagger", HERE / "scripts" / "record_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls: list[tuple[int, dict]] = []

    class ImmediatePool:
        def __init__(self, workers, mp_context=None):
            self.workers = workers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, fn, seed, **work):
            calls.append((seed, work))
            future = Future()
            future.set_result(
                {"seed": seed, "cleared": True, "steps": 2, "levels_cleared": 1}
            )
            return future

    monkeypatch.setattr(module, "ProcessPoolExecutor", ImmediatePool)
    module.main(
        [
            "--seeds",
            "5-5",
            "--out",
            str(tmp_path / "out"),
            "--chain",
            "--stop-level",
            "3",
            "--route-root",
            str(tmp_path / "routes"),
            "--workers",
            "1",
        ]
    )
    assert len(calls) == 1
    seed, work = calls[0]
    assert seed == 5
    assert work["chain"] is True
    assert work["start_level"] == 1
    assert work["stop_level"] == 3
    assert work["routes_root"] == tmp_path / "routes"
    assert work["max_steps"] == 30000
    assert work["route_dir"] == "data/plans/routes_frames_plus/L21"

    calls.clear()
    module.main(["--seeds", "6-6", "--out", str(tmp_path / "single"), "--workers", "1"])
    seed, work = calls[0]
    assert seed == 6
    assert work["chain"] is False
    assert work["start_level"] == 21
    assert work["stop_level"] is None
    assert work["routes_root"] is None
    assert work["max_steps"] == 5000

    base = ["--seeds", "1-1", "--out", str(tmp_path / "x")]
    for extra in (
        ["--stop-level", "3"],
        ["--route-root", str(tmp_path / "routes")],
        ["--chain", "--start-level", "3", "--stop-level", "3"],
        ["--chain", "--start-level", "3", "--stop-level", "2"],
    ):
        with pytest.raises(SystemExit):
            module.main([*base, *extra])


def test_train_sim_dagger_uses_explicit_chain_masks_and_level_filter(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from killscreen.ppo import load_checkpoint

    base_path = tmp_path / "base.pt"
    _write_policy(base_path, "maze_turns_actions_history", 280)
    folder = tmp_path / "examples" / "1"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(12, 280)).astype(np.float32)
    actions = rng.integers(0, 5, size=12, dtype=np.int64)
    np.save(folder / "maze_turns_actions_history.npy", obs)
    np.save(folder / "actions.npy", actions)
    np.save(folder / "scores.npy", np.full((12, 5), np.nan, np.float32))
    states = np.zeros((13, 8), dtype=np.int64)
    states[:, 1] = 3
    states[:, 3] = np.arange(13)
    states[:, 4] = 244 - np.arange(13)
    states[:, 5] = 3
    states[:, 6] = 3
    np.save(folder / "states.npy", states)
    np.save(
        folder / "keys.npy",
        np.array(
            [
                "level",
                "level_substate",
                "death_flag",
                "dots_eaten",
                "dots_remaining",
                "ghosts_eaten",
                "lives",
                "score",
            ]
        ),
    )
    live = np.ones(12, dtype=bool)
    live[3] = False
    np.save(folder / "live.npy", live)
    levels = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    np.save(folder / "levels.npy", levels)
    spec = importlib.util.spec_from_file_location(
        "train_sim_dagger", HERE / "scripts" / "train_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = module.load_rows(
        [tmp_path / "examples"],
        obs_mode="maze_turns_actions_history",
        death_window=60,
    )
    assert data["live"].tolist() == live.tolist()
    assert data["levels"].tolist() == levels.tolist()
    out = tmp_path / "out.pt"
    module.main(
        [
            "--examples",
            str(tmp_path / "examples"),
            "--obs-mode",
            "maze_turns_actions_history",
            "--resume",
            str(base_path),
            "--out",
            str(out),
            "--levels",
            "2",
            "--updates",
            "1",
            "--batch",
            "4",
        ]
    )
    _, meta = load_checkpoint(str(out))
    assert meta["obs_mode"] == "maze_turns_actions_history"
    assert meta["obs_shape"] == [280]
    with pytest.raises(SystemExit, match="no rows from levels"):
        module.main(
            [
                "--examples",
                str(tmp_path / "examples"),
                "--obs-mode",
                "maze_turns_actions_history",
                "--resume",
                str(base_path),
                "--out",
                str(tmp_path / "other.pt"),
                "--levels",
                "3",
                "--updates",
                "0",
            ]
        )


def test_train_sim_dagger_smoke_on_synthetic_rows(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    from killscreen.ppo import (
        ActorCritic,
        PPOConfig,
        _space_from_meta,
        load_checkpoint,
        save_checkpoint,
    )

    meta = {
        "game": "pacman",
        "obs_mode": "maze_turns",
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [150],
        "ram_dim": 0,
        "n_actions": 5,
    }
    base_path = tmp_path / "base.pt"
    model = ActorCritic(_space_from_meta(meta), 5)
    save_checkpoint(str(base_path), model, PPOConfig(), meta=meta)
    folder = tmp_path / "examples" / "1"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(20, 150)).astype(np.float32)
    with torch.no_grad():
        base_actions = model.actor(torch.from_numpy(obs)).argmax(1).numpy()
    np.save(folder / "maze_turns.npy", obs)
    np.save(folder / "actions.npy", ((base_actions + 1) % 5).astype(np.int64))
    np.save(folder / "scores.npy", np.full((20, 5), np.nan, np.float32))
    states = np.zeros((21, 8), dtype=np.int64)
    states[:, 1] = 3
    states[:, 3] = np.arange(21)
    states[:, 4] = 244 - np.arange(21)
    states[:, 5] = 3
    np.save(folder / "states.npy", states)
    np.save(folder / "policy_played.npy", np.ones(20, dtype=np.int8))
    spec = importlib.util.spec_from_file_location(
        "train_sim_dagger", HERE / "scripts" / "train_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "out.pt"
    module.main(
        [
            "--examples",
            str(tmp_path / "examples"),
            "--resume",
            str(base_path),
            "--out",
            str(out),
            "--mask",
            "disagree",
            "--updates",
            "2",
            "--batch",
            "8",
        ]
    )
    trained, saved_meta = load_checkpoint(str(out))
    assert saved_meta["obs_mode"] == "maze_turns"
    before = model.actor[1].weight
    after = trained.actor[1].weight
    assert not torch.equal(before, after)


def _write_dagger_rows(
    folder: Path, obs: np.ndarray, actions: np.ndarray | None = None, obs_mode: str = "maze_turns"
) -> None:
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    if actions is None:
        actions = rng.integers(0, 5, size=len(obs), dtype=np.int64)
    np.save(folder / f"{obs_mode}.npy", obs.astype(np.float32))
    np.save(folder / "actions.npy", actions.astype(np.int64))
    np.save(folder / "scores.npy", np.full((len(obs), 5), np.nan, np.float32))
    states = np.zeros((len(obs) + 1, 8), dtype=np.int64)
    states[:, 1] = 3
    states[:, 3] = np.arange(len(obs) + 1)
    states[:, 4] = 244 - np.arange(len(obs) + 1)
    states[:, 5] = 3
    np.save(folder / "states.npy", states)
    np.save(folder / "policy_played.npy", np.ones(len(obs), dtype=np.int8))


def test_train_sim_dagger_widens_prefix_checkpoint_and_trains_from_scratch(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    import torch

    from killscreen.ppo import load_checkpoint

    base_path = tmp_path / "base.pt"
    base = _write_policy(base_path)
    rng = np.random.default_rng(1)
    obs = rng.normal(size=(20, 172)).astype(np.float32)
    _write_dagger_rows(tmp_path / "examples" / "1", obs, obs_mode="maze_turns_actions")
    spec = importlib.util.spec_from_file_location(
        "train_sim_dagger", HERE / "scripts" / "train_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wide_path = tmp_path / "wide.pt"
    module.main(
        [
            "--examples",
            str(tmp_path / "examples"),
            "--obs-mode",
            "maze_turns_actions",
            "--resume",
            str(base_path),
            "--out",
            str(wide_path),
            "--updates",
            "0",
        ]
    )
    widened, saved_meta = load_checkpoint(str(wide_path))
    assert saved_meta["obs_mode"] == "maze_turns_actions"
    assert saved_meta["obs_shape"] == [172]
    weight = widened.actor[0].fc[0].weight
    old_weight = base.actor[0].fc[0].weight
    assert weight.shape == (old_weight.shape[0], 172)
    assert torch.equal(weight[:, :150], old_weight)
    assert torch.count_nonzero(weight[:, 150:]) == 0
    trained_path = tmp_path / "trained.pt"
    module.main(
        [
            "--examples",
            str(tmp_path / "examples"),
            "--obs-mode",
            "maze_turns_actions",
            "--resume",
            str(base_path),
            "--out",
            str(trained_path),
            "--updates",
            "2",
            "--batch",
            "8",
        ]
    )
    trained, trained_meta = load_checkpoint(str(trained_path))
    assert trained_meta["obs_mode"] == "maze_turns_actions"
    assert trained_meta["obs_shape"] == [172]
    assert not torch.equal(trained.actor[1].weight, widened.actor[1].weight)
    scratch_path = tmp_path / "scratch.pt"
    module.main(
        [
            "--examples",
            str(tmp_path / "examples"),
            "--obs-mode",
            "maze_turns_actions",
            "--out",
            str(scratch_path),
            "--updates",
            "2",
            "--batch",
            "8",
        ]
    )
    _, scratch_meta = load_checkpoint(str(scratch_path))
    assert scratch_meta["obs_mode"] == "maze_turns_actions"
    assert scratch_meta["obs_shape"] == [172]


def test_train_sim_dagger_refuses_incompatible_obs_mode(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import numpy as _np

    base_path = tmp_path / "base.pt"
    _write_policy(base_path, "maze_turns_actions", 172)
    obs = _np.zeros((6, 150), dtype=np.float32)
    _write_dagger_rows(tmp_path / "examples" / "1", obs, obs_mode="maze_turns")
    spec = importlib.util.spec_from_file_location(
        "train_sim_dagger", HERE / "scripts" / "train_sim_dagger.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match="cannot resume on maze_turns"):
        module.main(
            [
                "--examples",
                str(tmp_path / "examples"),
                "--obs-mode",
                "maze_turns",
                "--resume",
                str(base_path),
                "--out",
                str(tmp_path / "out.pt"),
                "--updates",
                "1",
            ]
        )


def test_mixed_levels_wrapper_switches_displayed_level(board_path: Path) -> None:
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "train_sim_ppo", HERE / "scripts" / "train_sim_ppo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_levels("1,2,5-7") == [1, 2, 5, 6, 7]
    assert module.parse_weights("1,2") == [1.0, 2.0]
    table = np.array([0, 1, 2, 3], dtype=np.uint8)
    env = module.make_env(
        str(board_path),
        levels=[1, 2, 5],
        level_weights=[0.0, 1.0, 0.0],
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        obs_mode="maze",
        random_directions=table,
    )
    try:
        assert env.unwrapped.board["random_directions"] == [0, 1, 2, 3]
        _, info = env.reset(seed=1)
        assert info["level_display"] == 2
        _, info = env.reset()
        assert info["level_display"] == 2
        env.unwrapped.level = 1
        env.unwrapped.save_state("here")
        _, info = env.reset(options={"state": "here", "frames": 1})
        assert info["level_display"] == 2
    finally:
        env.close()
    plain = module.make_env(
        str(board_path), sticky_action_prob=0.0, start_delay_max_frames=0, obs_mode="maze"
    )
    try:
        assert "random_directions" not in plain.unwrapped.board
    finally:
        plain.close()


def test_eval_sim_levels_random_directions_plumbing(
    board_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    import killscreen.sim_env as sim_env

    spec = importlib.util.spec_from_file_location(
        "eval_sim_levels", HERE / "scripts" / "eval_sim_levels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = tmp_path / "random_directions.npy"
    np.save(table, np.array([0, 1, 2, 3], dtype=np.uint8))
    loaded = module.load_random_directions(table)
    assert np.array_equal(loaded, np.array([0, 1, 2, 3]))
    assert module.load_random_directions(None) is None
    policy = tmp_path / "policy.pt"
    _write_policy(policy)
    captured = {}
    original = sim_env.SimPacmanEnv

    class Capture(original):
        def __init__(self, *args, **kwargs):
            captured["random_directions"] = kwargs.get("random_directions")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sim_env, "SimPacmanEnv", Capture)
    module.evaluate(
        str(policy),
        str(board_path),
        [1],
        [1],
        sticky=0.0,
        delay=0,
        max_steps=2,
        workers=1,
        random_directions=loaded,
    )
    assert np.array_equal(captured["random_directions"], loaded)
    kwargs_seen = {}

    def fake_evaluate(*args, **kwargs):
        kwargs_seen.update(kwargs)
        return {"levels": {}, "episodes": []}

    monkeypatch.setattr(module, "evaluate", fake_evaluate)
    module.main(["--policy", str(policy), "--random-directions", str(table)])
    assert np.array_equal(kwargs_seen["random_directions"], loaded)


def test_eval_sim_levels_parse_and_synthetic_evaluation(board_path: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from killscreen.ppo import ActorCritic, PPOConfig, _space_from_meta, save_checkpoint

    spec = importlib.util.spec_from_file_location(
        "eval_sim_levels", HERE / "scripts" / "eval_sim_levels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_levels("1,2,5-6") == [1, 2, 5, 6]
    assert module.parse_seeds("700000-700001,5") == [700000, 700001, 5]
    meta = {
        "game": "pacman",
        "obs_mode": "maze_turns",
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [150],
        "ram_dim": 0,
        "n_actions": 5,
    }
    path = tmp_path / "policy.pt"
    save_checkpoint(
        str(path), ActorCritic(_space_from_meta(meta), 5), PPOConfig(), meta=meta
    )
    summary = module.evaluate(
        str(path),
        str(board_path),
        [1, 2],
        [1, 2],
        sticky=0.0,
        delay=0,
        max_steps=5,
        workers=1,
    )
    assert set(summary["levels"]) == {"1", "2"}
    assert summary["levels"]["1"]["games"] == 2
    assert len(summary["episodes"]) == 4
    assert all(row["steps"] == 5 for row in summary["episodes"])


def test_compare_sim_mame_reports_per_seed_matches(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "compare_sim_mame", HERE / "scripts" / "compare_sim_mame.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sim = tmp_path / "sim.json"
    mame = tmp_path / "mame.json"
    sim.write_text(
        json.dumps(
            {
                "episodes": [
                    {"seed": 1, "level": 1, "cleared": 1, "lives": 3, "lives_lost": 1, "steps": 10},
                    {"seed": 2, "level": 1, "cleared": 0, "lives": 0, "steps": 20},
                    {"seed": 3, "level": 1, "cleared": 1, "lives": 3, "steps": 5},
                ]
            }
        )
    )
    mame.write_text(
        json.dumps(
            {
                "episodes": [
                    {"seed": 1, "levels_cleared": 1, "lives_lost_total": 1, "steps": 12},
                    {"seed": 2, "levels_cleared": 0, "lives_lost_total": 3, "steps": 21},
                ]
            }
        )
    )
    summary = module.compare(sim, mame, level=1)
    assert summary["sim_common"]["games"] == 2
    assert summary["sim_common"]["cleared"] == 1
    assert summary["mame_common"]["cleared"] == 1
    assert summary["clear_matches"] == 2
    assert summary["lives_matches"] == 2
    assert [row["seed"] for row in summary["pairs"]] == [1, 2]


def test_eval_mame_levels_parses_levels() -> None:
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "eval_mame_levels", HERE / "scripts" / "eval_mame_levels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.parse_levels("1,2,5-7") == [1, 2, 5, 6, 7]


def test_train_sim_ppo_smoke_and_resume(board_path: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from killscreen.eval import env_settings
    from killscreen.ppo import load_checkpoint

    script = HERE / "scripts" / "train_sim_ppo.py"
    out_dir = tmp_path / "run"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE / "src") + os.pathsep + env.get("PYTHONPATH", "")
    table = tmp_path / "random_directions.npy"
    np.save(table, np.array([0, 1, 2, 3], dtype=np.uint8))
    common = [
        sys.executable,
        str(script),
        "--board",
        str(board_path),
        "--random-directions",
        str(table),
        "--num-envs",
        "2",
        "--num-steps",
        "8",
        "--total-timesteps",
        "16",
        "--checkpoint-every",
        "16",
        "--sticky-action-prob",
        "0.25",
        "--start-delay-max-frames",
        "0",
        "--max-episode-steps",
        "30",
        "--num-minibatches",
        "2",
        "--critic-warmup",
        "0",
        "--near-deaths",
        "0.5",
        "--life-loss-ends-return",
        "--device",
        "cpu",
    ]
    first = subprocess.run(
        [*common, "--out-dir", str(out_dir)], env=env, capture_output=True, text=True, check=False
    )
    assert first.returncode == 0, first.stderr
    checkpoint = out_dir / "step_0000016.pt"
    assert checkpoint.exists()
    _, meta = load_checkpoint(str(checkpoint))
    assert meta["obs_mode"] == "maze_turns"
    assert meta["obs_shape"] == [150]
    assert meta["n_actions"] == 5
    assert meta["start_level"] == 21
    settings = env_settings(meta)
    assert settings["frame_skip"] == 4
    assert settings["start_level"] == 21
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["config"]["life_loss_ends_return"] is True

    resumed = subprocess.run(
        [
            *common,
            "--out-dir",
            str(tmp_path / "resumed"),
            "--resume",
            str(checkpoint),
            "--resume-logit-scale",
            "2",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert resumed.returncode == 0, resumed.stderr
    assert (tmp_path / "resumed" / "step_0000016.pt").exists()


def test_train_sim_rl_smoke_without_gate(board_path: Path, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    script = HERE / "scripts" / "train_sim_rl.py"
    out_dir = tmp_path / "rl_run"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE / "src") + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--board",
            str(board_path),
            "--num-envs",
            "2",
            "--num-steps",
            "8",
            "--sequence-length",
            "4",
            "--total-timesteps",
            "16",
            "--checkpoint-every",
            "16",
            "--update-epochs",
            "1",
            "--num-minibatches",
            "2",
            "--max-episode-steps",
            "30",
            "--device",
            "cpu",
            "--no-gate",
            "--out-dir",
            str(out_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (out_dir / "step_0000016.pt").exists()
    assert not (out_dir / "gate.jsonl").exists()
