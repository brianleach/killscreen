"""Start Donkey Kong at any level and screen, for practice and tests.

When a screen is cleared the game moves on through its own list of screens and sets its step
to "how high can you get?" (code at $178E and $193D). `start_at` writes what those lines
write, so the game itself then builds the screen, its bonus timer and its difficulty.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from killscreen.dkong_route import PLAYING

if TYPE_CHECKING:
    from killscreen.env import KillscreenEnv

BARRELS, CONVEYORS, ELEVATORS, RIVETS = 1, 2, 3, 4
# The screens of levels 1 to 5, as in the ROM at SCREEN_LIST. Later levels repeat the fifth.
ORDER = (
    (BARRELS, RIVETS),
    (BARRELS, ELEVATORS, RIVETS),
    (BARRELS, CONVEYORS, ELEVATORS, RIVETS),
    (BARRELS, CONVEYORS, BARRELS, ELEVATORS, RIVETS),
    (BARRELS, CONVEYORS, BARRELS, ELEVATORS, BARRELS, RIVETS),
)
SCREEN_LIST = 0x3A65

TIMER, STEP = 0x6009, 0x600A
SCREEN, LIVES, LEVEL, POINTER = 0x6227, 0x6228, 0x6229, 0x622A
HEIGHT, HEIGHT_POINTER = 0x622E, 0x622F  # how many Kongs "how high" shows, and for which screen
CLEAR_STAGE = 0x6388
HOW_HIGH = 0x08
MOST_FRAMES = 1200  # Mario could be moved 274 or 275 frames after the write


def screen_writes(level: int, screen: int, *, visit: int = 0) -> dict[int, int]:
    """The bytes that send the game to `screen` of `level`. Levels 4 and up show the barrels
    more than once; `visit` picks which time, from 0."""
    if not 1 <= level <= 21:
        raise ValueError(f"level {level} is not 1 to 21")  # 22 is the kill screen
    at = min(level, len(ORDER)) - 1
    places = [i for i, other in enumerate(ORDER[at]) if other == screen]
    if not 0 <= visit < len(places):
        raise ValueError(f"level {level} does not show screen {screen} {visit + 1} time(s)")
    place = places[visit]
    pointer = SCREEN_LIST + sum(map(len, ORDER[:at])) + place
    return {
        SCREEN: screen,
        LEVEL: level,
        POINTER: pointer & 0xFF,
        POINTER + 1: pointer >> 8,
        HEIGHT: min(place, 5),
        HEIGHT_POINTER: (pointer - 1) & 0xFF,
        CLEAR_STAGE: 0,
        TIMER: 0x30,
        STEP: HOW_HIGH,
    }


def start_at(
    env: KillscreenEnv, level: int, screen: int, *, visit: int = 0, lives: int | None = None
) -> tuple[np.ndarray | dict[str, np.ndarray], dict]:
    """Send a game in play to a screen and wait until Mario can be moved. Call it right after
    `env.reset`, whose seed then still decides the game. The env begins again there as after
    a reset, and this returns what `reset` returns."""
    if env.last_state["step"] != PLAYING:
        raise RuntimeError("start_at needs a game in play")
    writes = screen_writes(level, screen, visit=visit)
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
    counts = {key: env.last_state[key] for key in env.game.counters}
    return env._begin(*env._bridge_step("noop", 1), counts)
