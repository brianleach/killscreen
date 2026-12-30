"""Synthetic tests for learned-policy simulator evaluation and diagnostics.

All boards here are made up; no real maze board, state file or route is committed.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from killscreen.sim_eval import (
    POLICY_LOADERS,
    REPO_ROOT,
    ActorCriticPolicy,
    EnsemblePolicyAdapter,
    EpisodeTracker,
    LevelSplitPolicyAdapter,
    PolicyAdapter,
    block_seeds,
    check_seed_conflicts,
    ensure_runtime_output,
    evaluate,
    load_policy_adapter,
    load_seed_manifest,
    parse_levels,
    parse_seeds,
    register_policy_arch,
)

HERE = Path(__file__).resolve().parents[1]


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


def _write_policy(path: Path, meta_overrides: dict | None = None) -> Path:
    from killscreen.ppo import ActorCritic, PPOConfig, _space_from_meta, save_checkpoint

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
        "start_level": 21,
    }
    if meta_overrides:
        meta.update(meta_overrides)
    save_checkpoint(str(path), ActorCritic(_space_from_meta(meta), 5), PPOConfig(), meta=meta)
    return path


def _flat_state(**overrides: object) -> dict[str, object]:
    state: dict[str, object] = {
        "pacman_x": 60,
        "pacman_y": 52,
        "pacman_dir": 3,
        "level": 20,
        "level_substate": 3,
        "death_flag": 0,
        "lives": 3,
        "score": 0,
        "dots_eaten": 0,
        "dots_remaining": 244,
        "ghosts_eaten": 0,
    }
    state.update(overrides)
    return state


def _raw_state(**overrides: object) -> dict:
    raw = {
        "pacman": {"x": 60, "y": 52, "desired": "Right"},
        "death_age": 0,
        "death_late_slot": False,
        "ghosts": [
            {"x": 68, "y": 52, "dir": "Left", "planned_dir": "Left", "status": "Alive"},
            {"x": 100, "y": 100, "dir": "Up", "planned_dir": "Up", "status": "Alive"},
            {"x": 116, "y": 100, "dir": "Down", "planned_dir": "Down", "status": "Alive"},
            {"x": 124, "y": 100, "dir": "Right", "planned_dir": "Right", "status": "Alive"},
        ],
    }
    raw.update(overrides)
    return raw


def test_parse_specs_and_seed_manifest_guards() -> None:
    assert parse_levels("1,2,5-7") == [1, 2, 5, 6, 7]
    assert parse_seeds("700000-700001,5") == [700000, 700001, 5]
    manifest = load_seed_manifest()
    assert {"diagnostics", "selection", "final_test"} <= set(manifest["blocks"])
    assert block_seeds("diagnostics", manifest, count=3) == [800000, 800001, 800002]
    with pytest.raises(ValueError, match="final test"):
        block_seeds("final_test", manifest)
    assert block_seeds("final_test", manifest, count=1, allow_final=True) == [800200]
    check_seed_conflicts([800000], manifest)
    with pytest.raises(ValueError, match="final-test"):
        check_seed_conflicts([800200], manifest)
    final_conflicts = check_seed_conflicts([800200], manifest, allow_final=True)
    assert final_conflicts["final_test"] == ["final_test"]
    with pytest.raises(ValueError, match="spent"):
        check_seed_conflicts([760000], manifest)
    spent_conflicts = check_seed_conflicts([760000], manifest, allow_spent=True)
    assert len(spent_conflicts["spent"]) == 1


def test_runtime_output_guard(tmp_path: Path) -> None:
    assert (
        ensure_runtime_output(REPO_ROOT / "runs" / "x.json")
        == (REPO_ROOT / "runs" / "x.json").resolve()
    )
    assert (
        ensure_runtime_output(REPO_ROOT / "data" / "x.json")
        == (REPO_ROOT / "data" / "x.json").resolve()
    )
    outside = tmp_path / "x.json"
    assert ensure_runtime_output(outside) == outside.resolve()
    with pytest.raises(ValueError, match="runs/"):
        ensure_runtime_output(REPO_ROOT / "docs" / "x.json")
    with pytest.raises(ValueError, match="runs/"):
        ensure_runtime_output(REPO_ROOT / "src" / "x.json")


def test_episode_tracker_records_death_lives_loss_and_missed_turn() -> None:
    tracker = EpisodeTracker(21)
    info21 = {"level_display": 21, "level": 20}
    tracker.on_step(
        1,
        requested_action=1,
        played_action=1,
        previous_played_action=0,
        before_state=_flat_state(),
        after_state=_flat_state(pacman_dir=1),
        info=info21,
    )
    assert (tracker.turn_requests, tracker.sticky_overrides) == (1, 0)
    tracker.on_step(
        2,
        requested_action=4,
        played_action=1,
        previous_played_action=1,
        before_state=_flat_state(pacman_dir=1),
        after_state=_flat_state(pacman_dir=1),
        info=info21,
    )
    assert tracker.sticky_overrides == 1
    assert tracker.sticky_turn_overrides == 1
    assert tracker.missed_turn_candidates == 1
    tracker.on_step(
        3,
        requested_action=2,
        played_action=1,
        previous_played_action=1,
        before_state=_flat_state(pacman_dir=1),
        after_state=_flat_state(pacman_dir=1, death_flag=1),
        raw_state=_raw_state(),
        info=info21,
    )
    assert len(tracker.death_events) == 1
    death = tracker.death_events[0]
    assert death["step"] == 3
    assert death["sticky_override"] is True
    assert len(death["recent_actions"]) == 3
    assert len(death["ghosts"]) == 4
    tracker.on_step(
        4,
        requested_action=0,
        played_action=0,
        previous_played_action=1,
        before_state=_flat_state(death_flag=1),
        after_state=_flat_state(death_flag=16, level_substate=4, lives=2),
        raw_state=_raw_state(death_age=220),
        info=info21,
    )
    assert len(tracker.lives_lost_events) == 1
    lost = tracker.lives_lost_events[0]
    assert (lost["lives_before"], lost["lives_after"], lost["lives_lost"]) == (3, 2, 1)
    assert lost["death_start_step"] == 3
    assert lost["steps_since_death"] == 1
    assert death["lives_lost_step"] == 4
    tracker.on_step(
        5,
        requested_action=0,
        played_action=0,
        previous_played_action=0,
        before_state=_flat_state(lives=2),
        after_state=_flat_state(lives=2, level=21, score=100, dots_remaining=0),
        info={"level_display": 22, "level": 21},
    )
    record = tracker.record()
    assert record["death_count"] == 1
    assert len(record["level_clear_events"]) == 1
    clear = record["level_clear_events"][0]
    assert (clear["from_level"], clear["to_level"]) == (21, 22)
    assert clear["steps_on_level"] == 5
    assert clear["lives_lost_on_level"] == 1
    assert clear["deaths_on_level"] == 1
    assert tracker.highest_level == 22


def test_policy_adapter_and_arch_registration(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    path = _write_policy(tmp_path / "policy.pt")
    adapter, meta = load_policy_adapter(path)
    assert isinstance(adapter, ActorCriticPolicy)
    assert meta["obs_mode"] == "maze_turns"
    obs = np.zeros(150, dtype=np.float32)
    first = [adapter.act(obs, greedy=False, rng=np.random.default_rng(0)) for _ in range(4)]
    second = [adapter.act(obs, greedy=False, rng=np.random.default_rng(0)) for _ in range(4)]
    assert first == second
    greedy = adapter.act(obs, greedy=True, rng=np.random.default_rng(1))
    assert greedy == adapter.act(obs, greedy=True, rng=np.random.default_rng(2))

    class DummyPolicy(PolicyAdapter):
        def act(self, obs: object, *, greedy: bool, rng: np.random.Generator) -> int:
            del obs, greedy, rng
            return 2

    def loader(path: str, device: str, meta: dict) -> PolicyAdapter:
        del path, device
        return DummyPolicy(meta)

    meta = {"policy_arch": "test_recurrent", "obs_shape": [150], "n_actions": 5}
    dummy_path = tmp_path / "dummy.pt"
    torch.save({"model_state_dict": {}, "config": {}, "meta": meta}, dummy_path)
    register_policy_arch("test_recurrent", loader)
    try:
        dummy, loaded = load_policy_adapter(dummy_path)
        assert isinstance(dummy, DummyPolicy)
        assert loaded["policy_arch"] == "test_recurrent"
        dummy.reset(7)
        assert dummy.act(None, greedy=True, rng=np.random.default_rng(0)) == 2
    finally:
        POLICY_LOADERS.pop("test_recurrent", None)

    unknown_path = tmp_path / "unknown.pt"
    torch.save(
        {
            "model_state_dict": {},
            "config": {},
            "meta": {"policy_arch": "unknown_future", "obs_shape": [150], "n_actions": 5},
        },
        unknown_path,
    )
    with pytest.raises(ValueError, match="policy_arch"):
        load_policy_adapter(unknown_path)


def test_level_split_policy_adapter_and_loader(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    class Fixed(PolicyAdapter):
        def __init__(self, meta: dict, action: int) -> None:
            super().__init__(meta)
            self.action = action

        def act(self, obs: object, *, greedy: bool, rng: np.random.Generator) -> int:
            del obs, greedy, rng
            return self.action

    meta = {"obs_mode": "maze_turns", "obs_shape": [150], "frame_skip": 4, "n_actions": 5}
    early, late = Fixed(meta, 1), Fixed(meta, 3)
    split = LevelSplitPolicyAdapter(early, late, 21)
    rng = np.random.default_rng(0)
    split.observe_info({"level_display": 20})
    assert split.act(None, greedy=True, rng=rng) == 1
    split.observe_info({"level": 20})
    assert split.act(None, greedy=True, rng=rng) == 3
    with pytest.raises(ValueError, match="obs_shape"):
        LevelSplitPolicyAdapter(early, Fixed(meta | {"obs_shape": [108]}, 3), 21)

    early_path = _write_policy(tmp_path / "early.pt")
    late_path = _write_policy(tmp_path / "late.pt")
    early_ckpt = torch.load(early_path, map_location="cpu", weights_only=True)
    late_ckpt = torch.load(late_path, map_location="cpu", weights_only=True)
    out = tmp_path / "split.pt"
    torch.save(
        {
            "early": early_ckpt,
            "late": late_ckpt,
            "meta": late_ckpt["meta"] | {"policy_arch": "level_split", "split_level": 21},
        },
        out,
    )
    adapter, loaded = load_policy_adapter(out)
    assert isinstance(adapter, LevelSplitPolicyAdapter)
    assert loaded["split_level"] == 21


def test_ensemble_policy_adapter_loader(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    import torch

    paths = [_write_policy(tmp_path / f"m{i}.pt") for i in range(2)]
    members = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
    out = tmp_path / "ensemble.pt"
    torch.save(
        {
            "members": members,
            "meta": members[0]["meta"] | {"policy_arch": "ensemble", "ensemble_size": 2},
        },
        out,
    )
    adapter, loaded = load_policy_adapter(out)
    assert isinstance(adapter, EnsemblePolicyAdapter)
    assert loaded["ensemble_size"] == 2
    obs = np.zeros(150, dtype=np.float32)
    action = adapter.act(obs, greedy=True, rng=np.random.default_rng(0))
    assert 0 <= action < 5


def test_evaluate_synthetic_episode_and_diagnostics(tmp_path: Path) -> None:
    pytest.importorskip("killscreen_sim")
    pytest.importorskip("torch")
    board = tmp_path / "board.json"
    board.write_text(json.dumps(_corridor_board()))
    policy = _write_policy(tmp_path / "policy.pt")
    summary = evaluate(
        policy,
        board,
        levels=[1],
        seeds=[1, 2],
        mode="greedy",
        sticky=0.0,
        delay=0,
        max_steps=4,
        workers=1,
    )
    assert summary["summary"]["games"] == 2
    assert summary["summary"]["cleared"] == 0
    assert summary["levels"]["1"]["games"] == 2
    assert len(summary["episodes"]) == 2
    for row in summary["episodes"]:
        assert row["steps"] == 4
        assert row["truncated"] is True
        for key in (
            "cleared",
            "lives",
            "lives_lost",
            "score",
            "dots_eaten",
            "death_events",
            "lives_lost_events",
            "sticky_overrides",
            "missed_turn_candidates",
        ):
            assert key in row


def test_evaluate_maze_turns_actions_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("killscreen_sim")
    pytest.importorskip("torch")
    from killscreen.env import resolve_game
    from killscreen.pacman_turns_actions import turns_actions_feature_count

    board = tmp_path / "board.json"
    board.write_text(json.dumps(_corridor_board()))
    size = turns_actions_feature_count(resolve_game("pacman"))
    policy = _write_policy(
        tmp_path / "actions.pt",
        {"obs_mode": "maze_turns_actions", "obs_shape": [size]},
    )
    summary = evaluate(
        policy,
        board,
        levels=[1],
        seeds=[1],
        mode="greedy",
        sticky=0.0,
        delay=0,
        max_steps=4,
        workers=1,
    )
    assert summary["policy_meta"]["obs_mode"] == "maze_turns_actions"
    assert summary["episodes"][0]["steps"] == 4


def test_evaluate_maze_turns_actions_history_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("killscreen_sim")
    pytest.importorskip("torch")
    from killscreen.env import resolve_game
    from killscreen.pacman_turns_actions_history import turns_actions_history_feature_count

    board = tmp_path / "board.json"
    board.write_text(json.dumps(_corridor_board()))
    size = turns_actions_history_feature_count(resolve_game("pacman"))
    policy = _write_policy(
        tmp_path / "actions_history.pt",
        {"obs_mode": "maze_turns_actions_history", "obs_shape": [size]},
    )
    summary = evaluate(
        policy,
        board,
        levels=[1],
        seeds=[1],
        mode="greedy",
        sticky=0.0,
        delay=0,
        max_steps=4,
        workers=1,
    )
    assert summary["policy_meta"]["obs_mode"] == "maze_turns_actions_history"
    assert summary["policy_meta"]["obs_shape"] == [280]
    assert summary["episodes"][0]["steps"] == 4


def test_eval_sim_learned_script_blocks_and_output(tmp_path: Path) -> None:
    pytest.importorskip("killscreen_sim")
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "eval_sim_learned", HERE / "scripts" / "eval_sim_learned.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    board = tmp_path / "board.json"
    board.write_text(json.dumps(_corridor_board()))
    policy = _write_policy(tmp_path / "policy.pt")
    common = [
        "--policy",
        str(policy),
        "--board",
        str(board),
        "--levels",
        "1",
        "--sticky",
        "0",
        "--delay",
        "0",
        "--max-steps",
        "2",
        "--workers",
        "1",
    ]
    out = tmp_path / "out.json"
    module.main([*common, "--seeds", "1", "--out", str(out)])
    data = json.loads(out.read_text())
    assert data["episodes"][0]["seed"] == 1
    assert data["seed_block"] is None
    out2 = tmp_path / "out2.json"
    module.main([*common, "--seed-block", "diagnostics", "--seed-count", "1", "--out", str(out2)])
    data2 = json.loads(out2.read_text())
    assert data2["episodes"][0]["seed"] == 800000
    assert data2["seed_block"] == "diagnostics"
    with pytest.raises(SystemExit):
        module.main([*common, "--seed-block", "final_test", "--seed-count", "1"])
    with pytest.raises(SystemExit):
        module.main([*common, "--seeds", "760000"])
