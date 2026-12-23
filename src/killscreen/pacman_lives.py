"""Pac-Man training that pays for clearing levels without losing lives."""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from killscreen.near_death import NearDeathStarts

State = dict[str, int]

# All the dots of a level together, the clear on top of them, and a lost life.
DOTS, CLEARED, LOST = 5.0, 5.0, -5.0
# Steps to wait for the next life or level, intermissions included.
WAIT_LIMIT = 1000


def live(state: State) -> bool:
    playing = state["level_substate"] == 3 and not state["death_flag"]
    return playing and state["dots_remaining"] > 0


class PacmanLives(NearDeathStarts):
    """Whole games, and for a share `start_prob` of the episodes LIMIT steps that start just before
    this env lost a life, on whatever level that was, and end sooner if it is lost again.

    A lost life or a clear is paid when it happens. The wait for the next life or level belongs
    to the same step, as no move counts in it."""

    LIMIT = 120

    def __init__(self, env: gym.Env, start_prob: float) -> None:
        super().__init__(env)
        self.start_prob = start_prob

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        self._begin()
        env = self.env
        self.practice = False
        if seed is None and self.own and env.np_random.random() < self.start_prob:
            env.reset(options={"state": self._own_start(), "frames": 1})
            # The view knows where everyone is heading only from the second state on.
            obs, _, _, _, info = env.step(0)
            self.practice = live(env.last_state)
        if not self.practice:
            obs, info = env.reset(seed=seed)
        return obs, info | {"practice_start": int(self.practice)}

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        env, before = self.env, self.env.last_state
        self._save(wanted=not self.practice)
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
        waited = 0
        while not (over or truncated or live(env.last_state)):
            if waited == WAIT_LIMIT:
                raise RuntimeError(f"no play after {WAIT_LIMIT} steps: {env.last_state}")
            obs, _, over, truncated, info = env.step(0)
            waited += 1
        truncated = truncated or (self.practice and self.steps == self.LIMIT)
        return obs, reward, over, truncated, info | {"practice_start": int(self.practice)}
