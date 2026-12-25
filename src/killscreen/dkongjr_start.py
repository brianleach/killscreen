"""Start Donkey Kong Jr. at any level and screen, for practice and tests.

When a screen is cleared the game moves on through its own list of screens and sets its step to
building the next one (code at $178F, for the chains $193D and $5F40). `start_at` writes what
those lines write, so the game itself then builds the screen, its bonus and its enemies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from killscreen.env import KillscreenEnv

SPRINGBOARD, JUNGLE, CHAINS, ELECTRIC = 1, 2, 3, 4
# The screens of levels 1 to 6, as in the ROM at SCREEN_LIST. Later levels repeat the sixth.
ORDER = (
    (JUNGLE, CHAINS),
    (JUNGLE, SPRINGBOARD, CHAINS),
    (JUNGLE, ELECTRIC, CHAINS),
    *((JUNGLE, SPRINGBOARD, ELECTRIC, CHAINS),) * 3,
)
SCREEN_LIST = 0x3A65

PLAYING = 12
SETUP = 10
TIMER, STEP = 0x6009, 0x600A
SCREEN, LIVES, LEVEL, POINTER = 0x6227, 0x6228, 0x6229, 0x622A
CLEAR_STAGE = 0x6388
MOST_FRAMES = 600  # Junior could be moved 147 frames after the write


def screen_writes(level: int, screen: int) -> dict[int, int]:
    """The bytes that send the game to `screen` of `level`."""
    if not 1 <= level <= 21:
        raise ValueError(f"level {level} is not 1 to 21")  # 22 is the kill screen
    at = min(level, len(ORDER)) - 1
    if screen not in ORDER[at]:
        raise ValueError(f"level {level} does not show screen {screen}")
    pointer = SCREEN_LIST + sum(map(len, ORDER[:at])) + ORDER[at].index(screen)
    return {
        SCREEN: screen,
        LEVEL: level,
        POINTER: pointer & 0xFF,
        POINTER + 1: pointer >> 8,
        CLEAR_STAGE: 0,
        TIMER: 0x30,
        STEP: SETUP,
    }


def start_at(
    env: KillscreenEnv, level: int, screen: int, *, lives: int | None = None
) -> tuple[np.ndarray, dict]:
    """Send a game in play to a screen and wait until Junior can be moved. Call it right after
    `env.reset`, whose seed then still decides the game. The env begins again there as after
    a reset, and this returns what `reset` returns."""
    if env.last_state["step"] != PLAYING:
        raise RuntimeError("start_at needs a game in play")
    writes = screen_writes(level, screen)
    if lives is not None:
        writes[LIVES] = lives
    env._bridge.write(writes)
    for _ in range(MOST_FRAMES):
        (step,), _, _ = env._bridge.step("noop", 1, reads=[(STEP, 1)], pixels=False)
        if step == PLAYING:
            break
    else:
        raise RuntimeError(f"level {level} screen {screen} never started")
    # A step would pay for the change of screen, could repeat the last action of the screen
    # before, and would leave that screen's frames in the stack.
    return env._begin(*env._bridge_step("noop", 1), {})
