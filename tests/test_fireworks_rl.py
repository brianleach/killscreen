"""Synthetic tests for the Fireworks text-observation RL pilot plumbing.

All boards are made up and written to temporary directories.  No runtime board
JSON, route, recording or network call is used.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from killscreen import fireworks_rl
from killscreen.fireworks_rl import (
    ByteAdapter,
    EpisodeConfig,
    load_api_key,
    make_rollout_fn,
    make_rows,
    play_episode,
    validate_trace_prefixes,
)
from killscreen.pacman_text import SimPacmanTextEnv
from killscreen.sim_env import SimPacmanEnv
from killscreen.text import parse_action

ROOT = Path(__file__).resolve().parents[1]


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


def _episode_config(board_path: Path, **kwargs) -> EpisodeConfig:
    defaults = {
        "board": board_path,
        "level": 21,
        "sticky_action_prob": 0.0,
        "start_delay_max_frames": 0,
        "frame_skip": 4,
        "max_episode_steps": 3,
        "end_on_level_clear": True,
    }
    return EpisodeConfig(**(defaults | kwargs))


def _fake_completion(prompt_ids: list[int], text: str) -> SimpleNamespace:
    tokens = list(text.encode("utf-8"))
    return SimpleNamespace(
        prompt_len=len(prompt_ids),
        full_tokens=list(prompt_ids) + tokens,
        sampling_logprobs=[-0.25] * len(tokens),
        finish_reason="stop",
        logprobs_echoed=False,
    )


def test_text_wrapper_renders_deterministic_maze_observation(board_path: Path) -> None:
    env = SimPacmanTextEnv(
        SimPacmanEnv(
            board_path,
            level=21,
            sticky_action_prob=0.0,
            start_delay_max_frames=0,
            obs_mode="maze",
        )
    )
    try:
        obs, info = env.reset(seed=0)
        assert isinstance(obs, str)
        assert env.observation_space.contains(obs)
        lines = obs.splitlines()
        assert lines[0] == "maze:"
        grid = lines[1:32]
        assert len(grid) == 31
        assert all(len(row) == 28 for row in grid)
        assert "@" in obs
        assert "." in obs
        assert "status:" in lines[-1]
        assert "dots_remaining=" in lines[-1]
        assert info["level_display"] == 21
        names = env.unwrapped.game.action_names()
        for action in names:
            assert parse_action(action, names) == action
        assert parse_action("dance", names) is None

        obs2, reward, terminated, truncated, info2 = env.step(4)
        assert isinstance(obs2, str)
        assert env.observation_space.contains(obs2)
        assert obs2 != obs
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert info2["level_display"] == info["level_display"]
        assert isinstance(info2["dots_eaten"], int)

        env.reset(seed=0)
        obs_again, _ = env.reset(seed=0)
        env.step(4)
        assert env._text() == obs2
        assert obs_again == obs
    finally:
        env.close()


def test_play_episode_uses_game_reward_and_builds_extending_traces(board_path: Path) -> None:
    config = _episode_config(board_path, max_episode_steps=3)
    adapter = ByteAdapter()

    async def sample_fn(prompt_ids: list[int], **sample_kwargs):
        del sample_kwargs
        return _fake_completion(prompt_ids, "right")

    result = asyncio.run(
        play_episode(
            adapter=adapter,
            sample_fn=sample_fn,
            sample_kwargs={},
            row={"id": "seed-7", "seed": 7},
            config=config,
        )
    )
    assert result.error is None
    assert result.steps == 3
    assert result.actions == ["right", "right", "right"]
    assert result.parse_failures == 0
    assert len(result.traces) == 3
    validate_trace_prefixes(result.traces)
    for trace in result.traces:
        assert len(trace["completion_ids"]) == len(trace["completion_logprobs"])
        assert trace["parse_ok"] is True

    reference = SimPacmanEnv(
        board_path,
        level=21,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        frame_skip=4,
        obs_mode="maze",
        end_on_level_clear=True,
    )
    try:
        reference.reset(seed=7)
        expected_reward = 0.0
        for _ in range(3):
            _, reward, terminated, truncated, _ = reference.step(4)
            expected_reward += reward
            if terminated or truncated:
                break
        assert result.reward == pytest.approx(expected_reward)
        assert result.reward > 0.0
        assert result.score == reference.last_state["score"]
        assert result.dots_remaining == reference.last_state["dots_remaining"]
    finally:
        reference.close()


def test_play_episode_invalid_action_falls_back_to_legal_noop(board_path: Path) -> None:
    config = _episode_config(board_path, max_episode_steps=2)
    adapter = ByteAdapter()

    async def sample_fn(prompt_ids: list[int], **sample_kwargs):
        del sample_kwargs
        return _fake_completion(prompt_ids, "dance")

    result = asyncio.run(
        play_episode(
            adapter=adapter,
            sample_fn=sample_fn,
            sample_kwargs={},
            row={"id": "seed-3", "seed": 3},
            config=config,
        )
    )
    assert result.error is None
    assert result.steps == 2
    assert result.actions == ["noop", "noop"]
    assert result.parse_failures == 2
    assert all(trace["parse_ok"] is False for trace in result.traces)
    validate_trace_prefixes(result.traces)


def test_play_episode_drops_episode_with_missing_logprobs(board_path: Path) -> None:
    config = _episode_config(board_path, max_episode_steps=1)
    adapter = ByteAdapter()

    async def sample_fn(prompt_ids: list[int], **sample_kwargs):
        del sample_kwargs
        return SimpleNamespace(
            prompt_len=len(prompt_ids),
            full_tokens=list(prompt_ids) + [97],
            sampling_logprobs=None,
            finish_reason="stop",
        )

    result = asyncio.run(
        play_episode(
            adapter=adapter,
            sample_fn=sample_fn,
            sample_kwargs={},
            row={"id": "seed-4", "seed": 4},
            config=config,
        )
    )
    assert result.traces == []
    assert result.error is not None


def test_make_rollout_fn_calls_mocked_sampler_without_network(
    board_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[list[int], dict]] = []

    class FakeSampler:
        async def sample_with_prompt_tokens(self, prompt_ids, **kwargs):
            calls.append((list(prompt_ids), dict(kwargs)))
            return [_fake_completion(list(prompt_ids), "right")]

    setup = SimpleNamespace(
        sampler=FakeSampler(),
        sample_kwargs={
            "max_tokens": 16,
            "temperature": 1.0,
            "max_seq_len": 2048,
            "logprobs": True,
        },
        tokenizer=None,
        tokenizer_id="fake",
        base_model=None,
    )
    monkeypatch.setattr(fireworks_rl, "_build_adapter", lambda _setup, _name: ByteAdapter())
    monkeypatch.setattr(
        fireworks_rl,
        "_pack_episode",
        lambda result: {"reward": result.reward, "turns": len(result.traces)},
    )
    config = _episode_config(board_path, max_episode_steps=2)
    rollout_fn = make_rollout_fn(setup, task=config, renderer_name="fake")
    packed = asyncio.run(rollout_fn({"id": "row-0", "seed": 11}, sample_index=0))
    assert packed["turns"] == 2
    assert packed["reward"] > 0.0
    assert len(calls) == 2
    assert all(kwargs["n"] == 1 for _, kwargs in calls)
    assert all(kwargs["max_tokens"] == 16 for _, kwargs in calls)
    assert all(kwargs["logprobs"] is True for _, kwargs in calls)


def test_make_rows_are_fresh_and_deterministic() -> None:
    rows = make_rows(910000, 3, level=21)
    assert [row["seed"] for row in rows] == [910000, 910001, 910002]
    assert [row["id"] for row in rows] == ["pacman-910000", "pacman-910001", "pacman-910002"]
    assert all(row["level"] == 21 for row in rows)


def test_load_api_key_reads_env_file_without_printing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('OTHER=1\nexport FIREWORKS_API_KEY="fw-secret-test"\n')
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    key = load_api_key(env_file)
    assert key == "fw-secret-test"
    assert os.environ["FIREWORKS_API_KEY"] == "fw-secret-test"
    captured = capsys.readouterr()
    assert "fw-secret-test" not in captured.out
    assert "fw-secret-test" not in captured.err


def test_without_a_key_or_env_file_it_says_what_to_give(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Set it, or pass --env-file"):
        load_api_key(None)
    with pytest.raises(RuntimeError, match="not in .*none.env"):
        load_api_key(tmp_path / "none.env")


@pytest.mark.parametrize("name", ["train", "eval", "promote"])
def test_the_runner_scripts_assume_no_env_file(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    script = importlib.import_module(f"{name}_fireworks_rl")
    assert script.parser().get_default("env_file") is None


def test_no_tracked_file_names_a_home_folder() -> None:
    found = subprocess.run(
        ["git", "grep", "-IlE", "/(home|Users)/[a-z]+/"], cwd=ROOT, capture_output=True, text=True
    )
    assert found.stdout == ""


def test_dry_run_cli_is_local_and_writes_summary(
    board_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import train_fireworks_rl

    monkeypatch.setattr(
        train_fireworks_rl,
        "load_api_key",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("no key in dry run")),
    )
    run_dir = tmp_path / "dry"
    summary = train_fireworks_rl.main(
        [
            "--dry-run",
            "--board",
            str(board_path),
            "--dry-run-steps",
            "2",
            "--run-dir",
            str(run_dir),
        ]
    )
    assert summary["dry_run"] is True
    assert summary["result"]["turns"] == 2
    assert (run_dir / "dry_run.json").exists()


def test_promote_script_promotes_with_mocked_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import promote_fireworks_rl

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "result.json").write_text(
        json.dumps(
            {
                "training_session": "accounts/acme/trainingSessions/ts-1",
                "final_sampler_snapshot": "accounts/acme/run-1/pacman-rl-step-4",
            }
        )
    )
    (run_dir / "summary.json").write_text(
        json.dumps({"base_model": "accounts/fireworks/models/inkling-2-small"})
    )
    calls: list[tuple] = []

    class FakeClient:
        account_id = "acme"

        def __init__(self, *, api_key, base_url):
            calls.append(("init", api_key, base_url))

        def list_training_session_checkpoints(self, session):
            calls.append(("list", session))
            return [
                {
                    "name": "accounts/acme/trainingSessions/ts-1/checkpoints/pacman-rl-step-0",
                    "promotable": False,
                    "createTime": "1",
                },
                {
                    "name": "accounts/acme/trainingSessions/ts-1/checkpoints/pacman-rl-step-4",
                    "promotable": True,
                    "createTime": "2",
                },
            ]

        def promote_session_checkpoint(self, *, name, output_model_id, base_model):
            calls.append(("promote", name, output_model_id, base_model))
            return {"name": output_model_id}

        def delete_training_session(self, session):
            calls.append(("delete", session))

        def close(self):
            calls.append(("close",))

    fake_sdk = types.ModuleType("fireworks.training.sdk")
    fake_sdk.FireworksClient = FakeClient
    fake_sdk.validate_output_model_id = lambda value: [] if value == "pacman-rl-pilot" else ["bad"]
    fake_fireworks = types.ModuleType("fireworks")
    fake_training = types.ModuleType("fireworks.training")
    fake_fireworks.training = fake_training
    fake_training.sdk = fake_sdk
    monkeypatch.setitem(sys.modules, "fireworks", fake_fireworks)
    monkeypatch.setitem(sys.modules, "fireworks.training", fake_training)
    monkeypatch.setitem(sys.modules, "fireworks.training.sdk", fake_sdk)
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-test")
    payload = promote_fireworks_rl.main(
        [
            "--run-dir",
            str(run_dir),
            "--output-model-id",
            "pacman-rl-pilot",
            "--delete-session",
        ]
    )
    assert payload["model"] == "accounts/acme/models/pacman-rl-pilot"
    assert payload["checkpoint"].endswith("pacman-rl-step-4")
    assert ("delete", "accounts/acme/trainingSessions/ts-1") in calls
    assert any(call[0] == "promote" for call in calls)
    assert (run_dir / "promoted.json").exists()


@pytest.mark.parametrize("reply", [None, ""])
def test_a_missing_reply_marks_the_game_as_broken_off(board_path: Path, reply) -> None:
    async def sample_fn(prompt_ids: list[int], **sample_kwargs):
        del sample_kwargs
        return None if reply is None else _fake_completion(prompt_ids, reply)

    result = asyncio.run(
        play_episode(
            adapter=ByteAdapter(),
            sample_fn=sample_fn,
            sample_kwargs={},
            row={"id": "seed-5", "seed": 5},
            config=_episode_config(board_path),
        )
    )
    assert result.error is not None


def test_eval_totals_leave_out_broken_off_games() -> None:
    module = importlib.import_module("eval_fireworks_rl")
    game = {"reward": 1.0, "steps": 4, "parse_failures": 0, "level_display": 21}
    out = module.totals(
        [game | {"score": 100, "seed": 1}, game | {"score": 0, "seed": 2, "error": "x"}]
    )
    assert (out["games"], out["failed_games"], out["mean_score"]) == (1, 1, 100.0)
