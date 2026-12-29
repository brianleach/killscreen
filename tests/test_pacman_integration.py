"""Integration checks between recurrent PPO checkpoints and learned-policy evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from killscreen.sim_eval import RecurrentPolicyAdapter, load_policy_adapter


def test_recurrent_checkpoint_loads_through_eval_adapter(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import gymnasium as gym

    from killscreen.ppo_recurrent import (
        RecurrentActorCritic,
        RecurrentPPOConfig,
        save_checkpoint,
    )

    obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)
    model = RecurrentActorCritic(obs_space, 5, hidden_size=16, num_layers=2)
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
        "hidden_size": 16,
        "num_layers": 2,
    }
    path = tmp_path / "recurrent.pt"
    save_checkpoint(str(path), model, RecurrentPPOConfig(hidden_size=16, num_layers=2), meta=meta)

    adapter, loaded_meta = load_policy_adapter(path)
    assert isinstance(adapter, RecurrentPolicyAdapter)
    assert loaded_meta["policy_arch"] == "recurrent"
    obs = np.linspace(0.0, 1.0, 7, dtype=np.float32)
    adapter.reset(0)
    first = [adapter.act(obs, greedy=True, rng=np.random.default_rng(0)) for _ in range(3)]
    adapter.reset(0)
    second = [adapter.act(obs, greedy=True, rng=np.random.default_rng(0)) for _ in range(3)]
    assert first == second
    assert all(0 <= action < 5 for action in first)
    sampled = adapter.act(obs, greedy=False, rng=np.random.default_rng(1))
    assert 0 <= sampled < 5
    assert torch.isfinite(torch.tensor(float(sampled)))
