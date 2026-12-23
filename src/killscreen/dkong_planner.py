"""Pick Mario's next move on the barrel screen by playing plans ahead in MAME.

Like killscreen.planner, it saves the live machine, tries plans from that state and
loads it back, and each try draws its own sticky actions. A plan is a few set moves,
then the shortest walk to the top, jumping barrels that come within `reach` pixels.
"""

from __future__ import annotations

import random

from killscreen.dkong_route import (
    LADDERS,
    PLAYING,
    State,
    best_ladder,
    distance_left,
    girder_at,
    ground,
)
from killscreen.env import KillscreenEnv

ROOT = "planner"
HORIZON = 40
REPLAN_EVERY = 5
KEEP = 4
RETRIES = 3

WALK = "walk"
MOVES = (WALK, WALK, WALK, "noop", "left", "right", "jump_left", "jump_right", "jump")
MOVES += ("up", "down", "down")
# Pixels at which a plan jumps a barrel; 0 walks on without looking at barrels.
REACHES = (0, 20, 26, 32, 38)

BARRELS = tuple(tuple(f"barrel_{i}_{part}" for part in ("status", "x", "y")) for i in range(10))
# The one-byte fields a try needs. Reading the whole state every step is slower.
FIELDS = ("mario_alive", "mario_x", "mario_y", "mario_on_ladder", "mario_jumping")
FIELDS += ("step", "lives", "screen", *(key for barrel in BARRELS for key in barrel))
DYING = 0x0D
RANDOM = 0x6018

Plan = tuple[int, list[str]]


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
    """Plans for one env. Call `choose` before each step, while Mario is in play. A loaded state
    holds the game's random number, so the tries meet the barrels the live game will. With
    `sees_luck` off each try writes a random number of its own."""

    def __init__(
        self, env: KillscreenEnv, *, seed: int, plans: int = 14, sees_luck: bool = True
    ) -> None:
        self.env, self.game = env, env.game
        self.rng = random.Random(seed)
        self.plans = plans
        self.sees_luck = sees_luck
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
        if not self.sees_luck:
            env._bridge.write({RANDOM: self.rng.randrange(256)})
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
