"""Cheap tests for learned-policy MAME evaluation without ROMs or MAME.

Live MAME smoke test skips unless KILLSCREEN_ROM_PATH is set.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from killscreen import eval as eval_mod
from killscreen import mame_eval
from killscreen.mame_eval import (
    adapter_policy_factory,
    mame_env_kwargs,
    resolve_eval_seeds,
    run_level,
)
from killscreen.sim_eval import REPO_ROOT, PolicyAdapter

HERE = Path(__file__).resolve().parents[1]


class CountingAdapter(PolicyAdapter):
    def __init__(self) -> None:
        super().__init__({})
        self.resets: list[int | None] = []
        self.step = 0

    def reset(self, seed: int | None = None) -> None:
        self.resets.append(seed)
        self.step = 0

    def act(self, obs: object, *, greedy: bool, rng: np.random.Generator) -> int:
        del obs, greedy, rng
        self.step += 1
        return self.step


class FakeEpisodeEnv:
    rounds_per_level = 1
    frame_skip = 4
    step_states: list[dict] = []

    def __init__(self, max_steps: int = 3) -> None:
        self.max_steps = max_steps
        self.game = SimpleNamespace(rounds_per_level=1)
        self.last_state = {"lives": 3, "score": 0}
        self.episode_actions: list[list[int]] = []
        self.actions: list[int] = []

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        del options
        self.seed = seed
        self.actions = []
        self.episode_actions.append(self.actions)
        self.steps = 0
        self.last_state = {"lives": 3, "score": 0}
        info = {"dots_eaten": 0, "ghosts_eaten": 0, "level_display": 1, "lives": 3, "score": 0}
        return np.zeros(7, dtype=np.float32), info

    def step(self, action: int):
        self.actions.append(int(action))
        self.steps += 1
        self.last_state = {"lives": 3, "score": self.steps}
        info = {
            "dots_eaten": 0,
            "ghosts_eaten": 0,
            "level_display": 1,
            "lives": 3,
            "score": self.steps,
        }
        return np.zeros(7, dtype=np.float32), 0.0, self.steps >= self.max_steps, False, info


def test_adapter_factory_resets_once_per_episode_and_keeps_state_across_steps() -> None:
    adapter = CountingAdapter()
    factory = adapter_policy_factory(adapter, mode="greedy")
    env = FakeEpisodeEnv(max_steps=3)
    eval_mod.run_episode(env, factory(10), 10, max_steps=3)
    eval_mod.run_episode(env, factory(20), 20, max_steps=3)
    assert adapter.resets == [10, 20]
    assert env.episode_actions == [[1, 2, 3], [1, 2, 3]]


def test_recurrent_adapter_carries_hidden_state_and_resets_per_episode(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import gymnasium as gym

    from killscreen.ppo_recurrent import (
        RecurrentActorCritic,
        RecurrentPPOConfig,
        save_checkpoint,
    )
    from killscreen.sim_eval import RecurrentPolicyAdapter, load_policy_adapter

    obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)
    model = RecurrentActorCritic(obs_space, 5, hidden_size=8, num_layers=1)
    meta = {
        "game": "pacman",
        "obs_mode": "maze_turns",
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [7],
        "ram_dim": 0,
        "n_actions": 5,
        "start_level": 21,
        "recurrent": True,
        "policy_arch": "recurrent",
        "hidden_size": 8,
        "num_layers": 1,
    }
    path = tmp_path / "recurrent.pt"
    save_checkpoint(str(path), model, RecurrentPPOConfig(hidden_size=8, num_layers=1), meta=meta)
    adapter, loaded_meta = load_policy_adapter(path)
    assert isinstance(adapter, RecurrentPolicyAdapter)
    assert loaded_meta["obs_mode"] == "maze_turns"
    assert mame_env_kwargs(loaded_meta)["frame_skip"] == 4

    obs = np.linspace(0.0, 1.0, 7, dtype=np.float32)
    adapter.reset(3)
    initial = adapter.hidden.clone()
    first_action = adapter.act(obs, greedy=True, rng=np.random.default_rng(0))
    hidden_after_first = adapter.hidden.clone()
    adapter.act(obs, greedy=True, rng=np.random.default_rng(0))
    hidden_after_second = adapter.hidden.clone()
    assert torch.equal(initial, torch.zeros_like(initial))
    assert not torch.equal(hidden_after_first, initial)
    assert not torch.equal(hidden_after_second, hidden_after_first)

    adapter.reset(3)
    assert torch.equal(adapter.hidden, initial)
    assert adapter.act(obs, greedy=True, rng=np.random.default_rng(0)) == first_action
    assert torch.equal(adapter.hidden, hidden_after_first)


def test_checkpoint_config_propagation_into_mame_play(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = CountingAdapter()
    meta = {
        "obs_mode": "maze_turns",
        "frame_skip": 5,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "start_level": 21,
        "n_actions": 5,
        "obs_shape": [150],
        "recurrent": True,
        "policy_arch": "recurrent",
    }
    captured: dict = {}

    def fake_play_games(game, factory, seeds, **kwargs):
        captured["game"] = game
        captured["seeds"] = list(seeds)
        captured["kwargs"] = kwargs
        rows = []
        for seed in seeds:
            factory(seed)
            rows.append(
                {
                    "seed": seed,
                    "levels_cleared": 1,
                    "lives_lost_total": 0,
                    "steps": 10,
                    "score": 100,
                    "terminated": True,
                    "lives_by_level": {"21": 3},
                    "lives_lost_by_level": {"21": 0},
                    "rounds_per_level": 1,
                }
            )
        return rows

    monkeypatch.setattr(mame_eval, "play_games", fake_play_games)
    result = run_level(
        "fake.pt",
        21,
        [2, 1],
        mode="greedy",
        sticky=0.25,
        delay=30,
        max_steps=123,
        workers=1,
        adapter=adapter,
        meta=meta,
    )
    assert captured["game"] == "pacman"
    assert captured["seeds"] == [2, 1]
    kwargs = captured["kwargs"]
    assert kwargs["start_level"] == 21
    assert kwargs["stop_after_level"] == 21
    assert kwargs["obs_mode"] == "maze_turns"
    assert kwargs["frame_skip"] == 5
    assert kwargs["stack_frames"] == 4
    assert kwargs["downscale"] == "area"
    assert kwargs["obs_size"] == (84, 84)
    assert kwargs["sticky_action_prob"] == 0.25
    assert kwargs["start_delay_max_frames"] == 30
    assert kwargs["max_steps"] == 123
    assert kwargs["record_dir"] is None
    assert adapter.resets == [2, 1]
    assert result["obs_mode"] == "maze_turns"
    assert result["frame_skip"] == 5
    assert result["level"] == 21
    assert [row["seed"] for row in result["episodes"]] == [1, 2]
    assert all(row["level"] == 21 for row in result["episodes"])
    assert result["summary"]["games"] == 2
    assert result["summary"]["cleared"] == 2
    assert result["summary"]["mean_lives_lost"] == 0.0
    assert result["summary"]["mean_steps"] == 10.0


def test_seed_guard_behavior() -> None:
    seeds, block = resolve_eval_seeds(seed_block="diagnostics", seed_count=3)
    assert seeds == [800000, 800001, 800002]
    assert block == "diagnostics"
    with pytest.raises(ValueError, match="final test"):
        resolve_eval_seeds(seed_block="final_test", seed_count=1)
    seeds, block = resolve_eval_seeds(
        seed_block="final_test", seed_count=1, confirm_final_test=True
    )
    assert seeds == [800200]
    assert block == "final_test"
    with pytest.raises(ValueError, match="spent"):
        resolve_eval_seeds(seeds="760000")
    seeds, block = resolve_eval_seeds(seeds="760000", allow_spent_seeds=True)
    assert seeds == [760000]
    assert block is None
    with pytest.raises(ValueError, match="unknown seed block"):
        resolve_eval_seeds(seed_block="not_a_block")


def _script_module(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, HERE / relative)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_output_schema_and_compare_compatibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _script_module("eval_mame_learned", "scripts/eval_mame_learned.py")
    adapter = CountingAdapter()
    meta = {
        "obs_mode": "maze_turns",
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "start_level": 21,
        "n_actions": 5,
        "obs_shape": [150],
        "recurrent": True,
        "policy_arch": "recurrent",
    }
    monkeypatch.setattr(module, "load_policy_adapter", lambda path, device="cpu": (adapter, meta))

    def fake_run_level(policy, level, seeds, **kwargs):
        return {
            "policy": policy,
            "level": level,
            "seeds": list(seeds),
            "mode": kwargs["mode"],
            "sticky": kwargs["sticky"],
            "start_delay_max_frames": kwargs["delay"],
            "obs_mode": meta["obs_mode"],
            "frame_skip": meta["frame_skip"],
            "episodes": [
                {
                    "seed": seeds[0],
                    "level": level,
                    "levels_cleared": 1,
                    "lives_lost_total": 1,
                    "lives_by_level": {str(level): 2},
                    "lives_lost_by_level": {str(level): 1},
                    "steps": 12,
                    "score": 500,
                }
            ],
            "summary": {
                "games": 1,
                "cleared": 1,
                "clear_rate": 1.0,
                "mean_lives_lost": 1.0,
                "mean_steps": 12.0,
                "mean_score": 500.0,
                "total_lives_lost": 1,
            },
        }

    monkeypatch.setattr(module, "run_level", fake_run_level)
    out_dir = tmp_path / "out"
    module.main(
        [
            "--policy",
            "fake.pt",
            "--levels",
            "21",
            "--seeds",
            "800000",
            "--tag",
            "cand",
            "--out-dir",
            str(out_dir),
        ]
    )
    mame_path = out_dir / "cand_L21.json"
    data = json.loads(mame_path.read_text())
    assert data["level"] == 21
    assert data["seeds"] == [800000]
    assert data["seed_block"] is None
    assert data["policy_meta"]["obs_mode"] == "maze_turns"
    row = data["episodes"][0]
    for key in ("seed", "levels_cleared", "lives_lost_total", "steps"):
        assert key in row
    assert row["level"] == 21

    compare = _script_module("compare_sim_mame", "scripts/compare_sim_mame.py")
    sim_path = tmp_path / "sim.json"
    sim_path.write_text(
        json.dumps(
            {
                "episodes": [
                    {"seed": 800000, "level": 21, "cleared": 1, "lives": 2, "steps": 10}
                ]
            }
        )
    )
    summary = compare.compare(sim_path, mame_path, level=21)
    assert summary["clear_matches"] == 1
    assert summary["lives_matches"] == 1
    assert summary["pairs"][0]["mame_cleared"] is True
    assert summary["pairs"][0]["mame_lives_lost"] == 1

    with pytest.raises(SystemExit):
        module.main(
            [
                "--policy",
                "fake.pt",
                "--levels",
                "21",
                "--seeds",
                "800000",
                "--out-dir",
                str(REPO_ROOT / "docs" / "bad_runtime_output"),
            ]
        )
    with pytest.raises(SystemExit):
        module.main(
            [
                "--policy",
                "fake.pt",
                "--levels",
                "21",
                "--seed-block",
                "final_test",
                "--seed-count",
                "1",
                "--out-dir",
                str(tmp_path / "final"),
            ]
        )
    with pytest.raises(SystemExit):
        module.main(
            [
                "--policy",
                "fake.pt",
                "--levels",
                "21",
                "--seeds",
                "760000",
                "--out-dir",
                str(tmp_path / "spent"),
            ]
        )


def test_live_mame_learned_smoke(tmp_path: Path) -> None:
    if not os.environ.get("KILLSCREEN_ROM_PATH"):
        pytest.skip("KILLSCREEN_ROM_PATH not set")
    if shutil.which("mame") is None:
        pytest.skip("mame not installed")
    pytest.importorskip("torch")
    import gymnasium as gym

    from killscreen.ppo_recurrent import (
        RecurrentActorCritic,
        RecurrentPPOConfig,
        save_checkpoint,
    )

    obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(150,), dtype=np.float32)
    model = RecurrentActorCritic(obs_space, 5, hidden_size=8, num_layers=1)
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
        "start_level": 1,
        "recurrent": True,
        "policy_arch": "recurrent",
        "hidden_size": 8,
        "num_layers": 1,
    }
    path = tmp_path / "recurrent.pt"
    save_checkpoint(str(path), model, RecurrentPPOConfig(hidden_size=8, num_layers=1), meta=meta)
    result = run_level(
        path,
        1,
        [999999],
        mode="greedy",
        sticky=0.0,
        delay=0,
        max_steps=2,
        workers=1,
    )
    assert result["summary"]["games"] == 1
    assert result["episodes"][0]["seed"] == 999999
