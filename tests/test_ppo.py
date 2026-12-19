import gymnasium as gym
import numpy as np
import torch

from killscreen.ppo import (
    ActorCritic,
    PPOConfig,
    greedy_action,
    load_checkpoint,
    save_checkpoint,
)


def _spaces(mode: str):
    pixels = gym.spaces.Box(0, 255, shape=(4, 84, 84), dtype=np.uint8)
    if mode == "pixels":
        return pixels
    return gym.spaces.Dict(
        {"pixels": pixels, "ram": gym.spaces.Box(0.0, 1.0, shape=(12,), dtype=np.float32)}
    )


def _obs(mode: str, batch: int = 2):
    pixels = np.random.randint(0, 256, (batch, 4, 84, 84), dtype=np.uint8)
    if mode == "pixels":
        return pixels
    return {"pixels": pixels, "ram": np.random.rand(batch, 12).astype(np.float32)}


def _single(obs):
    if isinstance(obs, dict):
        return {k: v[0] for k, v in obs.items()}
    return obs[0]


def _to_torch(obs):
    if isinstance(obs, dict):
        return {k: torch.as_tensor(v) for k, v in obs.items()}
    return torch.as_tensor(obs)


def test_actor_critic_shapes_both_obs_modes():
    for mode in ("pixels", "pixels+ram"):
        model = ActorCritic(_spaces(mode), 5)
        obs = _to_torch(_obs(mode))
        action, logprob, entropy, value = model.get_action_and_value(
            obs, torch.zeros(2, dtype=torch.long)
        )
        assert action.shape == (2,)
        assert logprob.shape == (2,)
        assert entropy.shape == (2,)
        assert value.shape == (2,)


def test_checkpoint_round_trip_and_greedy_action(tmp_path):
    for mode in ("pixels", "pixels+ram"):
        model = ActorCritic(_spaces(mode), 5)
        meta = {
            "game": "pacman",
            "obs_mode": mode,
            "frame_skip": 4,
            "stack_frames": 4,
            "obs_size": [84, 84],
            "obs_shape": [4, 84, 84],
            "ram_dim": 12 if mode == "pixels+ram" else 0,
            "n_actions": 5,
        }
        path = tmp_path / f"ckpt_{mode.replace('+', '_')}.pt"
        save_checkpoint(str(path), model, PPOConfig(), meta=meta)
        loaded, loaded_meta = load_checkpoint(str(path), device="cpu")
        assert loaded_meta == meta
        action = greedy_action(loaded, _single(_obs(mode, batch=1)), device="cpu")
        assert 0 <= action < 5
