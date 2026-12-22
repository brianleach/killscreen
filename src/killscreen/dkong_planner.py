"""Pick Mario's next move on the barrel screen by playing plans ahead in MAME.

Like killscreen.planner, it saves the live machine, tries plans from that state and
loads it back, and each try draws its own sticky actions. A plan is a few set moves,
then the shortest walk to the top, jumping barrels that come within `reach` pixels.
"""

from __future__ import annotations

import random
from functools import cache

import numpy as np

from killscreen.env import KillscreenEnv

ROOT = "planner"
HORIZON = 40
REPLAN_EVERY = 5
KEEP = 4
RETRIES = 3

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

WALK = "walk"
MOVES = (WALK, WALK, WALK, "noop", "left", "right", "jump_left", "jump_right", "jump")
MOVES += ("up", "down", "down")
# Pixels at which a plan jumps a barrel; 0 walks on without looking at barrels.
REACHES = (0, 20, 26, 32, 38)

BARRELS = tuple(tuple(f"barrel_{i}_{part}" for part in ("status", "x", "y")) for i in range(10))
# The one-byte fields a try needs. Reading the whole state every step is slower.
FIELDS = ("mario_alive", "mario_x", "mario_y", "mario_on_ladder", "mario_jumping")
FIELDS += ("step", "lives", "screen", *(key for barrel in BARRELS for key in barrel))
PLAYING, DYING = 0x0C, 0x0D

State = dict[str, int]
Plan = tuple[int, list[str]]


def ground(girder: int, x: int) -> float:
    if girder == len(GIRDERS):
        return TOP_Y
    xs, ys = zip(*GIRDERS[girder], strict=True)
    return float(np.interp(x, xs, ys))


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


def distance_left(state: State) -> float:
    x, y = state["mario_x"], state["mario_y"]
    girder = girder_at(x, y)
    if not state["mario_on_ladder"]:
        return route_cost(girder, x)
    ladder = min(LADDERS[girder], key=lambda ladder: abs(ladder - x))
    if abs(ladder - x) > 4:  # a broken ladder: he has to come back down first
        return route_cost(girder, x) + max(0.0, ground(girder, x) - y)
    return max(0.0, y - ground(girder + 1, ladder)) + route_cost(girder + 1, ladder)


def walk(state: State, before: State | None, reach: int) -> str:
    """Next move of the shortest way up. With `reach`, also jump barrels coming that
    close, and keep off a ladder with a barrel on it. `before` is the state a step ago."""
    x, y = state["mario_x"], state["mario_y"]
    girder, climbing = girder_at(x, y), state["mario_on_ladder"]
    ladder = best_ladder(girder, x)
    if reach and not state["mario_jumping"]:
        barrels = [
            (state[bx], state[by], abs(before[bx] - x) if before and before[status] else None)
            for status, bx, by in BARRELS
            if state[status]
        ]
        for bx, by, was in barrels:
            if climbing:
                if abs(bx - x) <= 8 and 0 < y - by < 60:
                    return "down"
            elif abs(by - y) <= 11 and abs(bx - x) <= reach and (was is None or abs(bx - x) < was):
                return "jump_right" if bx >= x else "jump_left"
        if not climbing and abs(x - ladder) <= 6:
            if any(abs(bx - ladder) <= 8 and 11 < y - by < 50 for bx, by, _ in barrels):
                return "noop"
    if climbing:
        # girder_at puts the last steps of a ladder on the girder above, where it is no ladder.
        foot = girder - 1 if girder and y > ground(girder, x) else girder
        return "up" if min(abs(full - x) for full in LADDERS[foot]) <= 4 else "down"
    if abs(x - ladder) <= 2:
        return "up"
    return "right" if x < ladder else "left"


class DkongPlanner:
    """Plans for one env. Call `choose` before each step, while Mario is in play."""

    def __init__(self, env: KillscreenEnv, *, seed: int, plans: int = 14) -> None:
        self.env, self.game = env, env.game
        self.rng = random.Random(seed)
        self.plans = plans
        self.index = {a.name: i for i, a in enumerate(self.game.actions)}
        self.reads = [spec for key in FIELDS for spec in self.game.ram[key].read_specs()]
        self.forget()

    def forget(self) -> None:
        """Drop the plan, when a life ends."""
        self.plan: Plan = (0, [])
        self.before: State | None = None
        self.age = 0
        # What each first move was worth, for the choice just made; None between plans.
        self.scores: dict[str, float] | None = None

    def choose(self, last_action: int) -> int:
        """Action to hold next; `last_action` is the one the env last ran."""
        state = self.env.last_state
        if state["screen"] != 1:
            raise ValueError(f"the planner only knows the barrel screen, not {state['screen']}")
        self.scores = None
        if self.age % REPLAN_EVERY == 0:
            self.plan = self._plan(state, self.game.actions[last_action].name)
        move = self._first_move(self.plan, state)
        reach, moves = self.plan
        self.plan = (reach, moves[1:])
        self.before = state
        self.age += 1
        return self.index[move]

    def _first_move(self, plan: Plan, state: State) -> str:
        reach, moves = plan
        move = moves[0] if moves else WALK
        return walk(state, self.before, reach) if move == WALK else move

    def _plan(self, state: State, last: str) -> Plan:
        plans = [self.plan, (26, []), (32, [])] + [self._draw() for _ in range(self.plans)]
        self.env._bridge.save_state(ROOT)
        tries = [(plan, [self._play(plan, last, state)]) for plan in plans]
        tries.sort(key=lambda t: t[1][0], reverse=True)
        worth = []
        for plan, values in tries[:KEEP]:
            values += [self._play(plan, last, state) for _ in range(RETRIES)]
            worth.append((sum(values) / len(values), plan))
        self._rewind(last)
        self.scores = {}
        for value, plan in worth:
            move = self._first_move(plan, state)
            self.scores[move] = max(value, self.scores.get(move, value))
        return max(worth, key=lambda w: w[0])[1]

    def _draw(self) -> Plan:
        moves: list[str] = []
        for _ in range(self.rng.randint(1, 4)):
            moves += [self.rng.choice(MOVES)] * self.rng.randint(1, 10)
        return self.rng.choice(REACHES), moves

    def _rewind(self, last: str) -> None:
        """Back to the saved state. A load runs one frame with the input left held:
        hold the live game's last action, not the end of some other try."""
        bridge = self.env._bridge
        bridge.step(self.game.action_input_string(last), 1, pixels=False)
        bridge.load_state(ROOT)

    def _play(self, plan: Plan, last: str, start: State) -> float:
        """Play a plan from the saved state and score it: near the top, and alive."""
        env, (reach, moves) = self.env, plan
        self._rewind(last)
        state, before = start, None
        for step in range(HORIZON):
            move = moves[step] if step < len(moves) else WALK
            if move == WALK:
                move = walk(state, before, reach)
            before = state
            if self.rng.random() >= env.sticky_action_prob:
                last = move
            values, _, _ = env._bridge.step(
                self.game.action_input_string(last), env.frame_skip, reads=self.reads, pixels=False
            )
            state = dict(zip(FIELDS, values, strict=True))
            if state["screen"] != start["screen"] or state["step"] not in (PLAYING, DYING):
                return 400.0 - step
            if (
                not state["mario_alive"]
                or state["step"] == DYING
                or state["lives"] < start["lives"]
            ):
                return -300.0 + step - distance_left(start)
        return -distance_left(state)
