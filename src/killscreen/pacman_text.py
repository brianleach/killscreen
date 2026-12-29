"""Text observation wrapper for the Pac-Man simulator.

The wrapper reuses the same compact maze and status rendering as
``killscreen.text.render_state``, which is the format used for LLM
distillation.  It is deterministic and works on synthetic boards as well as the
runtime level-21 board JSON.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces

from killscreen.text import action_instructions, render_state

_TEXT_CHARSET = frozenset(chr(i) for i in range(32, 127)) | {"\n"}


class SimPacmanTextEnv(gym.Wrapper):
    """Return a compact text maze observation from a SimPacmanEnv.

    The inner environment's reward, done flags, info dict and action space are
    passed through unchanged.  Only the observation changes from the numpy maze
    view to the string returned by ``render_state``.
    """

    def __init__(self, env: gym.Env, *, max_length: int = 8192) -> None:
        super().__init__(env)
        base = self.env.unwrapped
        if not hasattr(base, "current_vram"):
            raise TypeError("SimPacmanTextEnv requires a SimPacmanEnv-compatible env")
        self.observation_space = spaces.Text(
            min_length=0,
            max_length=int(max_length),
            charset=_TEXT_CHARSET,
        )

    def _text(self) -> str:
        base = self.env.unwrapped
        state = base.last_state
        return render_state(base.game, state, base.current_vram(state))

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[str, dict[str, Any]]:
        _, info = self.env.reset(seed=seed, options=options)
        return self._text(), info

    def step(self, action: int) -> tuple[str, float, bool, bool, dict[str, Any]]:
        _, reward, terminated, truncated, info = self.env.step(action)
        return self._text(), reward, terminated, truncated, info

    @property
    def last_state(self) -> dict[str, int]:
        return self.env.last_state


def system_prompt(env: gym.Env) -> str:
    """Instruction header matching ``killscreen.text.action_prompt``."""
    return action_instructions(env.unwrapped.game)
