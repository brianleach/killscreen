"""Start Pac-Man at any level, for practice and tests.

When a board is cleared the game flashes it, then loads the next one: it adds one to the level
byte at 0x4E13, resets the dot counter at 0x4E0E, and advances its difficulty pointer at 0x4E0A
through the normal settings table at 0x0068 (code at 0x0A7C and 0x070E). The pointer stops at
the table's last entry (0x14), so levels 21 and up share the hardest board. `start_at` writes
what the last dot sets, including the difficulty pointer before the clear so the game loads the
target level's speeds, blue time and hurry counts. The level byte wraps, so level 1 is reached
by clearing level 256, and level 256 is the kill screen: the game draws its board with the right
half spoiled and it cannot be cleared.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

if TYPE_CHECKING:
    from killscreen.env import KillscreenEnv

LEVEL = 0x4E13
DOTS_EATEN = 0x4E0E
LEVEL_SUBSTATE = 0x4E04
GAME_STATE = 0x4E00
DIFFICULTY = 0x4E0A
LIVES = 0x4E14
DIFFICULTY_BASE = 0x0068  # normal difficulty settings table in ROM
LAST_DIFFICULTY = 20  # its last entry, 0x14, shared by levels 21 and up
PLAYING = 3
FIRST_LEVEL, KILLSCREEN = 1, 256
ALL_DOTS = 244
MOST_FRAMES = 3000  # intermissions after levels 2, 5, 9, 13 and 17 run past 600


def level_writes(level: int, *, lives: int | None = None) -> dict[int, int]:
    """The bytes that clear the board before `level`, so the game loads `level`."""
    if not FIRST_LEVEL <= level <= KILLSCREEN:
        raise ValueError(f"level {level} is not 1 to {KILLSCREEN}")
    index = min(level - 1, LAST_DIFFICULTY)
    pointer = DIFFICULTY_BASE + max(index - 1, -1)
    writes = {
        LEVEL: (level - 2) % 256,
        DOTS_EATEN: ALL_DOTS,
        DIFFICULTY: pointer & 0xFF,
        DIFFICULTY + 1: pointer >> 8,
    }
    if lives is not None:
        writes[LIVES] = lives
    return writes


def start_at(
    env: KillscreenEnv, level: int, *, lives: int | None = None, delay: int = 0
) -> tuple[np.ndarray | dict[str, np.ndarray], dict]:
    """Send a game in play to a fresh board of `level`. Call it right after `env.reset`, whose
    seed then still decides the game. `delay` frames of live play run first, as a reset's start
    delay does. The env begins again there as after a reset, and this returns what `reset`
    returns. The score is left where it was."""
    if delay < 0:
        raise ValueError("delay must be >= 0")
    state = env.last_state
    if not (
        state["game_state"] == PLAYING
        and state["level_substate"] == PLAYING
        and not state["death_flag"]
    ):
        raise RuntimeError("start_at needs a game in play")
    env._bridge.write(level_writes(level, lives=lives))
    want = (level - 1) % 256
    for _ in range(MOST_FRAMES):
        (substate, raw, eaten, game), _, _ = env._bridge.step(
            "noop",
            1,
            reads=[(LEVEL_SUBSTATE, 1), (LEVEL, 1), (DOTS_EATEN, 1), (GAME_STATE, 1)],
            pixels=False,
        )
        if substate == PLAYING and raw == want and eaten == 0 and game == PLAYING:
            break
    else:
        raise RuntimeError(f"level {level} never started")
    # A step would pay for the change of board, could repeat the last action of the board
    # before, and would leave that board's frames in the stack.
    counts = {key: env.last_state[key] for key in env.game.counters}
    return env._begin(*env._bridge_step("noop", 1 + delay), counts)


class PacmanStart(gym.Wrapper):
    """Start fresh episodes at a level, with a reset-like start delay. A saved-state or practice
    start is left where it is. Give the wrapped env no start delay of its own: the reset would
    spend those frames before the jump."""

    def __init__(
        self, env: gym.Env, level: int, *, lives: int | None = None, delay_max_frames: int = 0
    ) -> None:
        super().__init__(env)
        self.level, self.lives, self.delay_max_frames = level, lives, delay_max_frames

    def __getattr__(self, name: str):
        env = self.__dict__.get("env")
        if env is None:
            raise AttributeError(name)
        return getattr(env, name)

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        obs, info = self.env.reset(seed=seed, options=options)
        if (options and "state" in options) or info.get("practice_start"):
            return obs, info
        delay = (
            int(self.env.np_random.integers(0, self.delay_max_frames + 1))
            if self.delay_max_frames
            else 0
        )
        return start_at(self.env, self.level, lives=self.lives, delay=delay)
