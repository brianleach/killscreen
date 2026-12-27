"""Start Pac-Man at any level, for practice and tests.

When a board is cleared the game flashes it, then loads the next one: it adds one to the level
byte at 0x4E13 and resets the dot counter at 0x4E0E. `start_at` writes what the last dot sets,
so the game itself builds the board it would load after clearing the level before. The level
byte wraps, so level 1 is reached by clearing level 256, and level 256 is the kill screen: the
game draws its board with the right half spoiled and it cannot be cleared.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from killscreen.env import KillscreenEnv

LEVEL = 0x4E13
DOTS_EATEN = 0x4E0E
LEVEL_SUBSTATE = 0x4E04
GAME_STATE = 0x4E00
LIVES = 0x4E14
PLAYING = 3
FIRST_LEVEL, KILLSCREEN = 1, 256
ALL_DOTS = 244
MOST_FRAMES = 600  # live play began 352 frames after the write in tests


def level_writes(level: int, *, lives: int | None = None) -> dict[int, int]:
    """The bytes that clear the board before `level`, so the game loads `level`."""
    if not FIRST_LEVEL <= level <= KILLSCREEN:
        raise ValueError(f"level {level} is not 1 to {KILLSCREEN}")
    writes = {LEVEL: (level - 2) % 256, DOTS_EATEN: ALL_DOTS}
    if lives is not None:
        writes[LIVES] = lives
    return writes


def start_at(
    env: KillscreenEnv, level: int, *, lives: int | None = None
) -> tuple[np.ndarray | dict[str, np.ndarray], dict]:
    """Send a game in play to a fresh board of `level`. Call it right after `env.reset`, whose
    seed then still decides the game. The env begins again there as after a reset, and this
    returns what `reset` returns. The score is left where it was."""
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
    return env._begin(*env._bridge_step("noop", 1), counts)
