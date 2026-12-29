"""Pac-Man near-death training wrapper for the simulator environment.

Same DOTS/CLEARED/LOST reward and LIMIT logic as PacmanLives.  By default a
cleared level ends the episode, which keeps the older single-level simulator
scripts unchanged.  Pass ``end_on_clear=False`` (or use ``SimChainEnv``) for
full-game episodes that continue through the next board.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from killscreen.near_death import NearDeathStarts
from killscreen.pacman_lives import CLEARED, DOTS, LOST, WAIT_LIMIT, live


class SimPacmanLives(NearDeathStarts):
    """Whole games, and for a share `start_prob` of the episodes LIMIT steps that start just
    before this env lost a life, on whatever level that was, and end sooner if it is lost
    again. A cleared level ends the episode unless ``end_on_clear`` is false.

    A lost life or a clear is paid when it happens. The wait for the next life belongs to the
    same step, as no move counts in it."""

    LIMIT = 120

    def __init__(self, env: gym.Env, start_prob: float, *, end_on_clear: bool = True) -> None:
        super().__init__(env)
        if not 0.0 <= start_prob <= 1.0:
            raise ValueError("start_prob must be in [0, 1]")
        self.start_prob = start_prob
        self.end_on_clear = bool(end_on_clear)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        self._begin()
        env = self.env
        self.practice = False
        saved = options is not None and "state" in options
        if (
            not saved
            and seed is None
            and self.own
            and env.np_random.random() < self.start_prob
        ):
            env.reset(options={"state": self._own_start(), "frames": 1})
            # The view knows where everyone is heading only from the second state on.
            obs, _, _, _, info = env.step(0)
            self.practice = live(env.last_state)
        if not self.practice:
            obs, info = env.reset(seed=seed, options=options)
        practice_start = int(self.practice or info.get("practice_start", 0))
        return obs, info | {"practice_start": practice_start}

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        env, before = self.env, self.env.last_state
        self._save(wanted=not self.practice and self.start_prob > 0)
        obs, _, over, truncated, info = env.step(action)
        state = env.last_state
        eaten = before["dots_remaining"] - state["dots_remaining"]
        reward = DOTS * eaten / (state["dots_eaten"] + state["dots_remaining"])
        if state["death_flag"]:
            reward += LOST
            self._keep()
            over = over or self.practice or state["lives"] == 1
        elif state["dots_remaining"] == 0:
            reward += CLEARED
            self.ring.clear()
            if self.end_on_clear:
                over = True
        waited = 0
        while not (over or truncated or live(env.last_state)):
            if waited == WAIT_LIMIT:
                raise RuntimeError(f"no play after {WAIT_LIMIT} steps: {env.last_state}")
            obs, _, over, truncated, info = env.step(0)
            waited += 1
        truncated = truncated or (self.practice and self.steps == self.LIMIT)
        practice_start = int(self.practice or info.get("practice_start", 0))
        return obs, reward, over, truncated, info | {"practice_start": practice_start}
