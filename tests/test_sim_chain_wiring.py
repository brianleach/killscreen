"""Synthetic tests for full-game chain wiring in RL training and evaluation.

All boards here are made up; no real maze board, state file or route is used.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("killscreen_sim")

from killscreen.sim_chain_env import SimChainEnv  # noqa: E402
from killscreen.sim_env import SimPacmanEnv  # noqa: E402
from killscreen.sim_eval import PolicyAdapter, evaluate, evaluate_chain, run_chain_episode  # noqa: E402

HERE = Path(__file__).resolve().parents[1]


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


def _train_module():
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "train_sim_rl_chain_wiring", HERE / "scripts" / "train_sim_rl.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_recurrent_policy(path: Path, *, action: int = 3, obs_dim: int = 108) -> Path:
    pytest.importorskip("torch")
    import torch

    from killscreen.ppo_recurrent import (
        RecurrentActorCritic,
        RecurrentPPOConfig,
        save_checkpoint,
    )

    meta = {
        "game": "pacman",
        "obs_mode": "maze",
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [obs_dim],
        "ram_dim": 0,
        "n_actions": 5,
        "start_level": 1,
        "recurrent": True,
        "policy_arch": "recurrent",
        "hidden_size": 8,
        "num_layers": 1,
        "chain": True,
        "chain_start_level": 1,
        "chain_stop_level": 3,
    }
    obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
    model = RecurrentActorCritic(obs_space, 5, hidden_size=8, num_layers=1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.actor.bias[action] = 10.0
    config = RecurrentPPOConfig(hidden_size=8, num_layers=1)
    save_checkpoint(str(path), model, config, meta=meta)
    return path


def test_train_make_env_chain_continues_levels_and_keeps_curriculum(tmp_path: Path) -> None:
    module = _train_module()
    board = tmp_path / "one_dot.json"
    board.write_text(json.dumps(_one_dot_board()))
    env = module.make_env(
        str(board),
        level=1,
        obs_mode="maze",
        sticky_start=0.0,
        sticky_end=0.25,
        start_delay_start=0,
        start_delay_end=30,
        chain=True,
        chain_stop_level=3,
        reward_mode="shaped",
        dot_reward=2.0,
        clear_bonus=20.0,
        step_cost=0.0,
    )
    try:
        assert isinstance(env.env.env, SimChainEnv)
        assert isinstance(env.unwrapped, SimPacmanEnv)
        _, info = env.reset(seed=1)
        assert info["level_display"] == 1
        _, reward, terminated, truncated, info = env.step(3)
        assert not terminated and not truncated
        assert info["level_display"] == 2
        assert info["levels_cleared"] == 1
        assert reward == pytest.approx(20.0)
        _, reward, terminated, truncated, info = env.step(3)
        assert terminated and not truncated
        assert info["level_display"] == 3
        assert info["levels_cleared"] == 2
        assert reward == pytest.approx(20.0)
        result = env.set_progress(0.5)
        assert env.unwrapped.sticky_action_prob == pytest.approx(0.125)
        assert env.unwrapped.start_delay_max_frames == 15
        assert result["sticky_action_prob"] == pytest.approx(0.125)
    finally:
        env.close()


def test_reward_shaper_pays_last_dots_on_level_clear() -> None:
    module = _train_module()

    class FakeLevelEnv(gym.Env):
        observation_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        action_space = gym.spaces.Discrete(2)

        def __init__(self) -> None:
            self.last_state = {
                "dots_remaining": 1,
                "dots_eaten": 243,
                "ghosts_eaten": 0,
                "lives": 3,
                "level": 20,
                "score": 0,
            }

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            self.last_state = {
                "dots_remaining": 244,
                "dots_eaten": 0,
                "ghosts_eaten": 0,
                "lives": 3,
                "level": 21,
                "score": 10,
            }
            return np.zeros(1, dtype=np.float32), 0.0, False, False, {}

    env = module.RewardShaper(
        FakeLevelEnv(),
        mode="shaped",
        dot_reward=2.0,
        ghost_reward=5.0,
        death_penalty=-10.0,
        clear_bonus=20.0,
        score_weight=0.0,
        step_cost=0.0,
    )
    env.reset()
    _, reward, _, _, _ = env.step(0)
    assert reward == pytest.approx(2.0 * 1 + 20.0)


def test_single_level_shaped_reward_pays_clear_bonus(tmp_path: Path) -> None:
    module = _train_module()
    board = tmp_path / "one_dot.json"
    board.write_text(json.dumps(_one_dot_board()))
    env = module.make_env(
        str(board),
        level=1,
        obs_mode="maze",
        sticky_start=0.0,
        sticky_end=0.0,
        start_delay_start=0,
        start_delay_end=0,
        near_deaths=0.0,
        reward_mode="shaped",
        dot_reward=1.0,
        clear_bonus=50.0,
        step_cost=0.0,
    )
    try:
        env.reset(seed=1)
        _, reward, terminated, truncated, _ = env.step(3)
        assert terminated and not truncated
        assert reward == pytest.approx(1.0 + 50.0)
    finally:
        env.close()


def test_chain_near_deaths_wrapper_and_snapshot_guard(tmp_path: Path) -> None:
    module = _train_module()
    board = tmp_path / "one_dot.json"
    board.write_text(json.dumps(_one_dot_board()))
    plain = module.make_env(
        str(board),
        level=1,
        obs_mode="maze",
        sticky_start=0.0,
        sticky_end=0.0,
        start_delay_start=0,
        start_delay_end=0,
        chain=True,
    )
    try:
        chain = plain.env.env
        assert isinstance(chain, SimChainEnv)
        assert chain.start_prob == 0.0
        plain.reset(seed=1)
        for _ in range(3):
            plain.step(3)
        assert chain.env._bridge._tmp is None
    finally:
        plain.close()
    near = module.make_env(
        str(board),
        level=1,
        obs_mode="maze",
        sticky_start=0.0,
        sticky_end=0.0,
        start_delay_start=0,
        start_delay_end=0,
        chain=True,
        near_deaths=0.5,
    )
    try:
        chain = near.env.env
        assert isinstance(chain, SimChainEnv)
        assert chain.start_prob == 0.5
    finally:
        near.close()


def test_train_cli_chain_smoke_and_metadata(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    board = tmp_path / "one_dot.json"
    board.write_text(json.dumps(_one_dot_board()))
    out_dir = tmp_path / "run"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE / "src") + os.pathsep + env.get("PYTHONPATH", "")
    command = [
        sys.executable,
        str(HERE / "scripts" / "train_sim_rl.py"),
        "--board",
        str(board),
        "--obs-mode",
        "maze",
        "--chain",
        "--chain-start-level",
        "1",
        "--chain-stop-level",
        "3",
        "--num-envs",
        "2",
        "--num-steps",
        "8",
        "--sequence-length",
        "4",
        "--total-timesteps",
        "16",
        "--num-minibatches",
        "2",
        "--sticky-start",
        "0",
        "--sticky-end",
        "0",
        "--start-delay-start",
        "0",
        "--start-delay-end",
        "0",
        "--max-episode-steps",
        "20",
        "--reward-mode",
        "shaped",
        "--near-deaths",
        "0.5",
        "--checkpoint-every",
        "16",
        "--log-every",
        "16",
        "--device",
        "cpu",
        "--torch-threads",
        "1",
        "--out-dir",
        str(out_dir),
    ]
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    checkpoint = out_dir / "step_0000016.pt"
    assert checkpoint.exists()
    import torch

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta = saved["meta"]
    assert meta["chain"] is True
    assert meta["chain_start_level"] == 1
    assert meta["chain_stop_level"] == 3
    assert meta["start_level"] == 1
    assert meta["obs_mode"] == "maze"
    assert meta["policy_arch"] == "recurrent"
    assert meta["recurrent"] is True
    records = [
        json.loads(line)
        for line in (out_dir / "train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    episodes = [record for record in records if record.get("type") == "episode"]
    assert episodes
    assert all("highest_level" in row and "levels_cleared" in row for row in episodes)


def test_train_cli_chain_flags_require_chain(tmp_path: Path) -> None:
    module = _train_module()
    with pytest.raises(SystemExit):
        module.main(["--chain-start-level", "1", "--out-dir", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        module.main(
            [
                "--chain",
                "--chain-start-level",
                "3",
                "--chain-stop-level",
                "3",
                "--out-dir",
                str(tmp_path / "x"),
            ]
        )


def test_run_chain_episode_resets_policy_once_across_levels(tmp_path: Path) -> None:
    board = tmp_path / "one_dot.json"
    board.write_text(json.dumps(_one_dot_board()))

    class AlwaysClear(PolicyAdapter):
        def __init__(self, meta: dict) -> None:
            super().__init__(meta)
            self.resets = 0
            self.acts = 0

        def reset(self, seed: int | None = None) -> None:
            del seed
            self.resets += 1

        def act(self, obs, *, greedy: bool, rng: np.random.Generator) -> int:
            del obs, greedy, rng
            self.acts += 1
            return 3

    meta = {
        "obs_mode": "maze",
        "frame_skip": 4,
        "obs_shape": [108],
        "n_actions": 5,
        "chain": True,
        "chain_start_level": 1,
    }
    adapter = AlwaysClear(meta)
    row = run_chain_episode(
        adapter,
        meta,
        board=board,
        start_level=1,
        stop_level=3,
        seed=5,
        mode="greedy",
        sticky=0.0,
        delay=0,
        max_steps=10,
    )
    assert adapter.resets == 1
    assert adapter.acts == 2
    assert row["seed"] == 5
    assert row["start_level"] == 1
    assert row["stop_level"] == 3
    assert row["highest_level"] == 3
    assert row["levels_cleared"] == 2
    assert row["lives_lost"] == 0
    assert row["score"] == 20
    assert row["steps"] == 2
    assert row["reached_stop"] is True
    assert row["terminated"] is True
    assert row["truncated"] is False
    assert len(row["level_clear_events"]) == 2


def test_evaluate_chain_recurrent_checkpoint_and_cli_guards(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    board = tmp_path / "one_dot.json"
    board.write_text(json.dumps(_one_dot_board()))
    policy = _write_recurrent_policy(tmp_path / "policy.pt", action=3, obs_dim=108)
    summary = evaluate_chain(
        policy,
        board,
        seeds=[1, 2],
        start_level=1,
        stop_level=3,
        mode="greedy",
        sticky=0.0,
        delay=0,
        max_steps=10,
        workers=1,
    )
    assert summary["chain"] is True
    assert summary["start_level"] == 1
    assert summary["stop_level"] == 3
    assert summary["summary"]["games"] == 2
    assert summary["summary"]["reached_stop"] == 2
    assert summary["summary"]["mean_highest_level"] == 3.0
    assert summary["summary"]["total_levels_cleared"] == 4
    assert summary["summary"]["mean_lives_lost"] == 0.0
    assert summary["summary"]["mean_score"] == 20.0
    assert summary["summary"]["mean_steps"] == 2.0
    assert all(row["highest_level"] == 3 for row in summary["episodes"])
    dispatched = evaluate(
        policy,
        board,
        seeds=[1],
        chain=True,
        chain_start_level=1,
        chain_stop_level=3,
        sticky=0.0,
        delay=0,
        max_steps=10,
        workers=1,
    )
    assert dispatched["chain"] is True

    spec = importlib.util.spec_from_file_location(
        "eval_sim_learned_chain_wiring", HERE / "scripts" / "eval_sim_learned.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "out.json"
    common = [
        "--policy",
        str(policy),
        "--board",
        str(board),
        "--chain",
        "--chain-start-level",
        "1",
        "--chain-stop-level",
        "3",
        "--sticky",
        "0",
        "--delay",
        "0",
        "--max-steps",
        "10",
        "--workers",
        "1",
    ]
    module.main([*common, "--seed-block", "diagnostics", "--seed-count", "1", "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["chain"] is True
    assert data["seed_block"] == "diagnostics"
    assert data["start_level"] == 1
    assert data["stop_level"] == 3
    row = data["episodes"][0]
    assert row["seed"] == 800000
    assert row["highest_level"] == 3
    assert row["levels_cleared"] == 2
    assert row["lives_lost"] == 0
    assert row["score"] == 20
    assert row["steps"] == 2
    with pytest.raises(SystemExit):
        module.main([*common, "--seed-block", "final_test", "--seed-count", "1"])
    with pytest.raises(SystemExit):
        module.main([*common, "--seeds", "760000"])
    with pytest.raises(SystemExit):
        module.main([*common, "--levels", "1"])

    fallback_out = tmp_path / "fallback.json"
    module.main(
        [
            "--policy",
            str(policy),
            "--board",
            str(board),
            "--chain",
            "--seed-block",
            "diagnostics",
            "--seed-count",
            "1",
            "--sticky",
            "0",
            "--delay",
            "0",
            "--max-steps",
            "3",
            "--workers",
            "1",
            "--out",
            str(fallback_out),
        ]
    )
    fallback = json.loads(fallback_out.read_text())
    assert fallback["start_level"] == 1
    assert fallback["stop_level"] == 3
    fallback_row = fallback["episodes"][0]
    assert fallback_row["highest_level"] == 3
    assert fallback_row["levels_cleared"] == 2
    assert fallback_row["reached_stop"] is True
    assert fallback_row["terminated"] is True
    assert fallback_row["truncated"] is False
