"""Full-game RL wrapper for the clean-room Pac-Man simulator.

``SimPacmanEnv`` already runs through level clear, intermission, death and
respawn on its own Rust engine.  This wrapper turns that into one training or
evaluation episode across levels 2 to 256: it pays the same DOTS, CLEARED and
LOST reward as ``SimPacmanLives`` but keeps playing after a cleared board, and
adds flat per-episode counters to the info dict.  It uses only the existing
``PySim`` API, so no planner routes or route files are involved.

Differences from ``SimPacmanLives``:
- a cleared level does not end the episode; the wrapper waits through the
  clear celebration and intermission until the next board is live;
- ``stop_at_level`` can end the episode when a chosen displayed level is
  reached (default: play until game over or ``max_episode_steps``);
- ``levels_cleared`` and ``lives_lost`` are added to every info dict.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym

from killscreen.sim_lives import SimPacmanLives


class SimChainEnv(SimPacmanLives):
    """Whole-game simulator episodes that continue across cleared levels.

    Wrap a ``SimPacmanEnv`` (with ``end_on_level_clear=False``; it is forced
    false here).  Sticky actions, start delay, frame skip, observations,
    practice starts and the save/load hooks all come from the inner env.
    """

    def __init__(
        self,
        env: gym.Env,
        start_prob: float = 0.0,
        *,
        stop_at_level: int | None = None,
    ) -> None:
        unwrapped = getattr(env, "unwrapped", env)
        if hasattr(unwrapped, "end_on_level_clear"):
            unwrapped.end_on_level_clear = False
        super().__init__(env, start_prob, end_on_clear=False)
        if stop_at_level is not None and int(stop_at_level) < 1:
            raise ValueError("stop_at_level must be >= 1")
        self.stop_at_level = None if stop_at_level is None else int(stop_at_level)
        self._levels_cleared = 0
        self._lives_lost = 0
        self._last_level_display = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        obs, info = super().reset(seed=seed, options=options)
        self._levels_cleared = 0
        self._lives_lost = 0
        self._last_level_display = int(info.get("level_display", 0))
        return obs, info | self._chain_info()

    def _chain_info(self) -> dict[str, int]:
        return {
            "levels_cleared": int(self._levels_cleared),
            "lives_lost": int(self._lives_lost),
        }

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        env = self.env
        before = env.last_state
        before_lives = int(before["lives"])
        before_death = int(before["death_flag"])
        obs, reward, terminated, truncated, info = super().step(action)
        state = env.last_state
        after_lives = int(state["lives"])
        after_death = int(state["death_flag"])
        display = int(info.get("level_display", self._last_level_display))
        self._levels_cleared += max(0, display - self._last_level_display)
        self._last_level_display = display
        lost = max(0, before_lives - after_lives)
        if after_death and not before_death and after_lives == before_lives:
            # The final death ends the episode on the collision frame, before
            # the inner engine decrements the lives counter at death_age 220.
            lost += 1
        self._lives_lost += lost
        if self.stop_at_level is not None and display >= self.stop_at_level:
            terminated = True
        return obs, reward, terminated, truncated, info | self._chain_info()

    @property
    def last_state(self) -> dict[str, int]:
        return self.env.last_state

    @property
    def _bridge(self):
        return self.env._bridge

    def save_state(self, name: str) -> None:
        self.env.save_state(name)

    def load_state(self, name: str) -> tuple[Any, dict]:
        obs, info = self.env.load_state(name)
        self._levels_cleared = 0
        self._lives_lost = 0
        self._last_level_display = int(info.get("level_display", 0))
        return obs, info | self._chain_info()
