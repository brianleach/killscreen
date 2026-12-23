"""The way up Donkey Kong's barrel screen, and a reward for following it."""

from __future__ import annotations

import shutil
from collections import deque
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

State = dict[str, int]

# The game's step while Mario can be moved.
PLAYING = 0x0C
DYING = 0x0D
# What a lost life and a cleared screen are paid in training.
LOST, CLEARED = -5.0, 10.0

# Mario's y while standing on each girder, as (x, y) points, bottom girder first.
GIRDERS = (
    ((48, 240), (112, 240), (203, 235)),
    ((51, 202), (115, 206), (203, 211)),
    ((51, 178), (131, 173), (203, 169)),
    ((51, 136), (131, 141), (203, 145)),
    ((51, 112), (91, 110), (203, 103)),
    ((51, 76), (147, 76), (203, 79)),
)
# x of the full ladders up from each girder. Broken ladders are left out.
LADDERS = ((203,), (51, 115), (131, 203), (51, 91), (203,), (147,))
TOP_Y = 48


@cache
def ground(girder: int, x: int) -> float:
    if girder == len(GIRDERS):
        return TOP_Y
    xs, ys = zip(*GIRDERS[girder], strict=True)
    return float(np.interp(x, xs, ys))


@cache
def girder_at(x: int, y: int) -> int:
    for girder in reversed(range(len(GIRDERS))):
        if ground(girder, x) >= y - 4:
            return girder
    return 0


def _cost_by(ladder: int, girder: int, x: int) -> float:
    top = ground(girder + 1, ladder)
    return abs(x - ladder) + ground(girder, ladder) - top + route_cost(girder + 1, ladder)


@cache
def best_ladder(girder: int, x: int) -> int:
    return min(LADDERS[girder], key=lambda ladder: _cost_by(ladder, girder, x))


@cache
def route_cost(girder: int, x: int) -> float:
    """Pixels to walk and climb to the top from a spot on a girder."""
    if girder == len(GIRDERS):
        return 0.0
    return _cost_by(best_ladder(girder, x), girder, x)


# At the left and right end of the girders: where barrels stop rolling, how far out they drift,
# and where they roll on, a girder lower. From the first to the last they take as long as
# rolling TURN pixels. Measured from logged games.
ENDS = ((28, 17, 44), (226, 237, 209))
TURN = 56
DRIFT = 0.375  # pixels a frame on the way out


def barrel_way(
    x: int, y: int, motion: int, foot: int, speed: int, girder: int, column: int
) -> float | None:
    """Pixels a rolling barrel still covers before it is at `column` of `girder`, if it takes
    no more ladders; None if it is past there. `motion`, `foot` and `speed` are its bytes in
    RAM: bit 0 of `motion` is going down a ladder, to y `foot`, and bit 3 falling off a girder's
    end, with `speed` 1 or 255 once it has landed and rolls back in."""
    on, way = girder_at(x, y), 0.0
    if motion & 1:
        on, way = girder_at(x, foot), max(0.0, foot - y)
    elif motion & 6 and bool(motion & 2) != (on % 2 == 1):
        # girder_at puts a barrel on the right of the top girder one too low.
        on += 1
    elif motion & 8:
        left_end = x < 128
        if (on % 2 == 0) == left_end:  # still beside the girder it is leaving
            on -= 1
        if on < 0:
            return None
        _, turn, landing = ENDS[0 if left_end else 1]
        if speed == (1 if left_end else 255):
            way = abs(x - landing)
        else:
            way = max(0, x - turn if left_end else turn - x) / DRIFT + abs(turn - landing)
        x = landing
    if on < girder:
        return None
    while on > girder:
        # Barrels roll right on odd girders and left on even ones.
        out, _, landing = ENDS[on % 2]
        way += max(0, x - out if on % 2 == 0 else out - x) + TURN
        x, on = landing, on - 1
    ahead = column - x if on % 2 else x - column
    return way + ahead if ahead >= 0 else None


# Ladders by which barrels come down to each girder: the broken ones too.
DROPS = ((99, 203), (51, 115), (83, 131, 203), (51, 91, 187), (107, 203), ())
# A wild barrel hits a girder at Mario's y there plus this, bottom girder first, but no sooner
# than 28 frames after the last one. It leaves Kong's hands at RELEASE and touches his girder.
LANDING = (0, 3, 3, 3, 3, 3)
LEAST_FALL = 24.5
RELEASE = 77
# Its sideways speed on levels 1, 2 and later while the oil is not lit, in pixels a frame.
UNLIT_SPEED = (1 / 256, 177 / 256, 233 / 256)


def wild_speed(x: float, state: State) -> float:
    """Pixels a frame a wild barrel moves right after it hits a girder at `x`. The game adds a
    random part, unless the oil is not lit or the difficulty is 5; this is the mean."""
    if not state["oil_lit"]:
        return UNLIT_SPEED[min(state["level"], 3) - 1]
    if state["difficulty"] <= 2:
        return 0.0
    if state["difficulty"] <= 4:
        return 1.5 if state["mario_x"] >= x else -0.5
    return (state["mario_x"] - x) / 64


def wild_way(
    x: float, y: float, speed: float, air: float, girder: int, state: State
) -> tuple[float, float, int] | None:
    """Frames until a wild barrel hits `girder`, its x there and the girders it hits before,
    each of which gives it a new speed; None if it is past there or leaves the screen. It has
    moved `speed` pixels a frame to the right for `air` frames since the last one."""
    top, frames, hits = y - air * air / 32, 0.0, 0
    for on in range(len(GIRDERS) - 1, girder - 1, -1):
        least = LEAST_FALL if top > RELEASE else 0.0
        at = x
        for _ in range(2):  # girders slope, so look again at the height where it comes down
            fall = ground(on, round(at)) + LANDING[on] - top
            left = max(0.0, (32 * max(fall, least)) ** 0.5 - air)
            at = x + speed * left
        if fall < least - 8:
            continue  # the girder it hit last, or one above
        if not 8 <= at <= 247:
            return None
        if on and (at > ENDS[1][0] if on % 2 else at < ENDS[0][0]):
            continue  # past the end of this girder
        frames, x = frames + left, at
        if on == girder:
            return frames, x, hits
        top, air, hits = ground(on, round(x)) + LANDING[on], 0.0, hits + 1
        speed = wild_speed(x, state)
    return None


def distance_left(state: State) -> float:
    x, y = state["mario_x"], state["mario_y"]
    girder = girder_at(x, y)
    if not state["mario_on_ladder"]:
        return route_cost(girder, x)
    ladder = min(LADDERS[girder], key=lambda ladder: abs(ladder - x))
    if abs(ladder - x) > 4:  # a broken ladder: he has to come back down first
        return route_cost(girder, x) + max(0.0, ground(girder, x) - y)
    return max(0.0, y - ground(girder + 1, ladder)) + route_cost(girder + 1, ladder)


def playing(state: State) -> bool:
    return state["step"] == PLAYING and state["mario_alive"] == 1


def screen_reward(before: State, state: State) -> float:
    """What a step on the barrel screen earned: a clear, a lost life, or progress up the route."""
    if state["screen"] != before["screen"]:
        return CLEARED
    if state["lives"] < before["lives"]:
        return LOST
    # Mario's position jumps while he dies and when he comes back.
    if playing(before) and playing(state):
        return (distance_left(before) - distance_left(state)) / 60
    return 0.0


class BarrelScreen(gym.Wrapper):
    """Pays `screen_reward` and ends the episode once the barrel screen is left."""

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        before = self.env.last_state
        obs, _, terminated, truncated, info = self.env.step(action)
        state = self.env.last_state
        over = terminated or state["screen"] != 1
        return obs, screen_reward(before, state), over, truncated, info


class BarrelStarts(gym.Wrapper):
    """The barrel screen, with part of the episodes starting just before a life was lost.

    `start_prob` of the episodes start from a saved machine and end with the life: half of
    them from the `.sta` files in `starts`, half from states this env saved LEADS steps
    before it lost lives in whole games. The others are whole games, up to the clear, and
    after BEGINNINGS of them they start from a saved beginning, which is much quicker. The
    beginnings are the barrel screens of `levels`, by turns.

    A lost life or a clear is paid when it happens, not when the game's counters change, and
    the info's `lives` drops then too. `idle` in the info marks observations of the wait for
    the next life, where no move counts."""

    LEADS = (15, 45)
    KEPT = 40
    SAVE_EVERY = 5
    BEGINNINGS = 8

    def __init__(
        self, env: gym.Env, starts: str | Path, start_prob: float, levels: Sequence[int]
    ) -> None:
        super().__init__(env)
        self.levels = levels
        self.files = sorted(Path(starts).resolve().glob("*.sta"))
        if not self.files:
            raise FileNotFoundError(f"no .sta files in {starts}")
        self.start_prob = start_prob
        self.own = self.begun = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        # Steps and slots of the states saved in this life.
        self.saved: deque[tuple[int, int]] = deque(maxlen=self.LEADS[1] // self.SAVE_EVERY + 1)
        self.steps = 0
        from killscreen.dkong_start import BARRELS, start_at  # it imports this module

        env, rng = self.env, self.env.np_random
        self.practice = seed is None and rng.random() < self.start_prob
        if self.practice:
            if self.own and rng.random() < 0.5:
                name = f"own{rng.integers(min(self.own, self.KEPT))}"
            else:
                chosen = int(rng.integers(len(self.files)))
                name = f"file{chosen}"
                link = env._bridge._state_path(name)
                if not link.exists():
                    link.symlink_to(self.files[chosen])
            obs, info = env.reset(options={"state": name, "frames": 1})
        elif seed is None and self.begun == self.BEGINNINGS:
            name = f"begin{rng.integers(self.BEGINNINGS)}"
            wait = 1 + int(rng.integers(env.start_delay_max_frames + 1))
            obs, info = env.reset(options={"state": name, "frames": wait})
        else:
            obs, info = env.reset(seed=seed)
            level = self.levels[self.begun % len(self.levels)]
            if level > 1:
                obs, info = start_at(env, level, BARRELS)
            if self.begun < self.BEGINNINGS:
                env._bridge.save_state(f"begin{self.begun}")  # taken when the next step starts
                obs, _, _, _, info = env.step(0)
                self.begun += 1
        self.lives, self.idle = env.last_state["lives"], False
        return obs, info | self._info(cleared=False)

    def _info(self, *, cleared: bool) -> dict[str, int]:
        # A game from a saved beginning is a whole one, whatever the env inside says.
        return {
            "cleared": int(cleared),
            "idle": int(self.idle),
            "lives": self.lives,
            "practice_start": int(self.practice),
        }

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        env, before = self.env, self.env.last_state
        if not (self.practice or self.idle) and self.steps % self.SAVE_EVERY == 0:
            slot = self.steps // self.SAVE_EVERY % self.saved.maxlen
            env._bridge.save_state(f"ring{slot}")
            self.saved.append((self.steps, slot))
        self.steps += 1
        obs, _, over, truncated, info = env.step(action)
        state = env.last_state
        reward, cleared = 0.0, False
        if self.idle:
            self.idle = not playing(state)
            if not self.idle:
                self.lives = state["lives"]
        elif playing(state):
            reward = screen_reward(before, state)
            self.lives = state["lives"]
        elif state["step"] == DYING or state["lives"] < before["lives"]:
            reward = LOST
            self.lives -= 1
            self.idle = True
            self._keep()
            over = over or self.practice or self.lives == 0
        else:
            reward, cleared, over = CLEARED, True, True
        return obs, reward, over, truncated, info | self._info(cleared=cleared)

    def _keep(self) -> None:
        """Copy one of the states saved LEADS steps before the life was lost."""
        near, far = self.LEADS
        slots = [slot for step, slot in self.saved if near <= self.steps - 1 - step <= far]
        self.saved.clear()
        if slots:
            path = self.env._bridge._state_path
            slot = slots[self.env.np_random.integers(len(slots))]
            shutil.copyfile(path(f"ring{slot}"), path(f"own{self.own % self.KEPT}"))
            self.own += 1
