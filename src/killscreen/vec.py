"""Vectorized Killscreen environments: N headless MAME processes in parallel."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import gymnasium as gym

from killscreen.env import KillscreenEnv
from killscreen.game import GameDef


def make_vector_env(
    game: str | Path | GameDef = "pacman",
    num_envs: int = 4,
    **env_kwargs: object,
) -> gym.vector.AsyncVectorEnv:
    if num_envs < 1:
        raise ValueError("num_envs must be >= 1")
    if isinstance(game, GameDef):
        raise TypeError("vector workers need a game path or name, not a GameDef instance")
    fns = [partial(KillscreenEnv, game, **env_kwargs) for _ in range(num_envs)]
    return gym.vector.AsyncVectorEnv(fns)
