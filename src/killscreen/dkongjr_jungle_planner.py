"""Pick Junior's next move in the jungle by playing plans ahead in MAME.

Like killscreen.dkong_rivet_planner. A plan may first go somewhere else, which is a chain of
whole moves, or hold one move for a while; then it takes the plain way to the key.
"""

from __future__ import annotations

import math
import random
from typing import NamedTuple

from killscreen.dkong_planner import RANDOM
from killscreen.dkongjr_jungle_route import (
    SNAPJAWS,
    frames_left,
    goals,
    guard,
    jungle,
    on_jungle,
    plain_way,
    snapjaws,
)
from killscreen.dkongjr_vines import PLAYING, Place, State
from killscreen.env import KillscreenEnv

ROOT = "planner"
HORIZON = 45
SETTLE = 15  # further steps a try gets to come down from a jump or a fall
REPLAN_EVERY, REPLAN_NEAR = 5, 2  # steps, and with a snapjaw near
KEEP = 4
# A stuck jump kills once in a while: few tries do not show it.
TRIES = 8
# The plain way is taken without a search if every try of it lived and gained this many frames.
QUICK = 0.5 * 4 * HORIZON
DEATH = 4000.0
NEAR = 48  # pixels from a snapjaw that a try should not end within
WATCHED = 72  # pixels from one that count as near for REPLAN_NEAR
FAR = 60 * 4  # frames a first goal may be away

REACHES = (0, 24, 32, 44)
HOLDS = ("noop", "noop", "left", "right", "up", "down", "jump", "jump_left", "jump_right")

FIELDS = ("junior_x", "junior_y", "junior_faces_right", "junior_on_vine", "junior_jumping")
FIELDS += ("junior_falling", "junior_alive", "junior_has_key", "step", "lives", "screen")
FIELDS += tuple(key for snapjaw in SNAPJAWS for key in snapjaw)


class Plan(NamedTuple):
    reach: int
    goal: frozenset[Place] | None = None
    holds: tuple[str, ...] = ()


class JunglePlanner:
    """Plans for one env. Call `choose` before each step, while `on_jungle`. With `sees_luck` off
    each try writes a random number of its own, where the game's would tell it which way the
    snapjaws will go."""

    def __init__(
        self, env: KillscreenEnv, *, seed: int, plans: int = 16, sees_luck: bool = True
    ) -> None:
        self.env, self.game = env, env.game
        self.rng = random.Random(seed)
        self.plans = plans
        self.sees_luck = sees_luck
        self.index = {a.name: i for i, a in enumerate(self.game.actions)}
        self.fields = [self.game.ram[key] for key in FIELDS]
        self.reads = [spec for field in self.fields for spec in field.read_specs()]
        self.forget()

    def forget(self) -> None:
        """Drop the plan, when a life ends."""
        self.plan = Plan(0)
        self.age = REPLAN_EVERY  # steps since it was made
        # What each first move was worth, for the choice just made; None between plans.
        self.scores: dict[str, float] | None = None

    def choose(self, last_action: int) -> int:
        """Action to hold next; `last_action` is the one the env last ran."""
        state = self.env.last_state
        if not on_jungle(state):
            raise ValueError("the planner only knows the jungle, with Junior in play")
        self.terrain = jungle(state)
        last = self.game.actions[last_action].name
        self.scores = None
        if self.terrain.place(state) is None:
            # Nothing he does in the air counts. Plan anew as soon as he lands.
            self.age = REPLAN_EVERY
            return self.index["noop"]
        near = self._nearest(state) < WATCHED
        if self.age >= (REPLAN_NEAR if near else REPLAN_EVERY):
            self.plan, self.age = self._plan(state, last), 0
        move, self.plan = self._move(self.plan, state, last)
        self.age += 1
        return self.index[move]

    def _move(self, plan: Plan, state: State, last: str) -> tuple[str, Plan]:
        """What a plan does now, and what is left of it."""
        if plan.goal and self.terrain.place(state) in plan.goal:
            plan = plan._replace(goal=None)
        if plan.goal:
            return self.terrain.follow(state, self.terrain.frames_to(plan.goal), last), plan
        if plan.holds:
            left = plan._replace(holds=plan.holds[1:])
            return guard(self.terrain, plan.holds[0], state, last), left
        return plain_way(self.terrain, state, last, plan.reach), plan

    def _plan(self, state: State, last: str) -> Plan:
        self.env._bridge.save_state(ROOT)
        plain, values = Plan(0), []
        enough = QUICK - frames_left(self.terrain, self.terrain.place(state))
        while len(values) < TRIES and min(values, default=math.inf) > enough:
            values.append(self._play(plain, last, state))
        if min(values) > enough:
            worth = [(sum(values) / len(values), plain)]
        else:
            worth = self._search(state, last, (plain, values))
        self._rewind(last)
        self.scores = {}
        for value, plan in worth:
            move, _ = self._move(plan, state, last)
            self.scores[move] = max(value, self.scores.get(move, value))
        return max(worth, key=lambda w: w[0])[1]

    def _search(
        self, state: State, last: str, plain: tuple[Plan, list[float]]
    ) -> list[tuple[float, Plan]]:
        """The best plans with their mean worth. The field is cut twice: every plan gets one try,
        the better ones three, and the best all."""
        plans = [self.plan, *(Plan(reach) for reach in REACHES[1:])]
        plans += [Plan(0, None, ("noop",) * wait) for wait in (4, 10, 20)]
        plans += self._draw(state)
        tries = [plain] + [(plan, []) for plan in plans]
        for keep, times in ((len(tries), 1), (2 * KEEP, 3), (KEEP, TRIES)):
            tries.sort(key=lambda t: sum(t[1]) / len(t[1]) if t[1] else 0, reverse=True)
            tries = tries[:keep]
            for plan, values in tries:
                values += [self._play(plan, last, state) for _ in range(times - len(values))]
        return [(sum(values) / len(values), plan) for plan, values in tries]

    def _nearest(self, state: State) -> float:
        """Pixels to the nearest snapjaw."""
        x, y = state["junior_x"], state["junior_y"]
        return min((abs(jx - x) + abs(jy - y) for jx, jy in snapjaws(state)), default=math.inf)

    def _draw(self, state: State) -> list[Plan]:
        place = self.terrain.place(state)
        near = [
            goal
            for goal in goals(self.terrain)
            if 0 < self.terrain.frames_to(goal).get(place, math.inf) <= FAR
        ]
        drawn = []
        for _ in range(self.plans):
            goal = self.rng.choice(near) if near and self.rng.random() < 0.6 else None
            holds: list[str] = []
            for _ in range(self.rng.randint(0 if goal else 1, 2)):
                holds += [self.rng.choice(HOLDS)] * self.rng.randint(1, 12)
            drawn.append(Plan(self.rng.choice(REACHES), goal, tuple(holds)))
        return drawn

    def _rewind(self, last: str) -> None:
        """Back to the saved state. A load runs one frame with the input left held:
        hold the live game's last action, not the end of some other try."""
        bridge = self.env._bridge
        bridge.step(self.game.action_input_string(last), 1, pixels=False)
        bridge.load_state(ROOT)

    def _play(self, plan: Plan, last: str, start: State) -> float:
        """Play a plan from the saved state and score it: few frames left, away from snapjaws,
        and alive."""
        env, terrain = self.env, self.terrain
        self._rewind(last)
        if not self.sees_luck:
            env._bridge.write({RANDOM: self.rng.randrange(256)})
        state = start
        for step in range(HORIZON + SETTLE):
            place = terrain.place(state)
            if step >= HORIZON and place:
                break
            move, plan = self._move(plan, state, last)
            if self.rng.random() >= env.sticky_action_prob:
                last = move
            values, _, _ = env._bridge.step(
                self.game.action_input_string(last), env.frame_skip, reads=self.reads, pixels=False
            )
            state = {
                key: field.decode([value])
                for key, field, value in zip(FIELDS, self.fields, values, strict=True)
            }
            if state["junior_has_key"]:
                return DEATH - 4 * (step + 1)
            if not state["junior_alive"] or state["step"] != PLAYING:
                return -2 * DEATH + 4 * step
        place = terrain.place(state)
        if place is None:
            return -DEATH
        return -frames_left(terrain, place) - 2 * max(0, NEAR - self._nearest(state))
