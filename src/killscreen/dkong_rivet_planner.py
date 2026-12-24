"""Pick Mario's next move on the rivet screen by playing plans ahead in MAME.

Like killscreen.dkong_planner. A plan is a way to treat fireballs, perhaps a rivet to take
first, and a few set moves, after which the shortest way is walked. The guard rules of
killscreen.dkong_rivet_route hold for all of it.
"""

from __future__ import annotations

import random

from killscreen.dkong_planner import RANDOM
from killscreen.dkong_rivet_route import (
    FIREBALLS,
    FLOOR_Y,
    NARROW,
    PLAIN,
    WIDE,
    Style,
    fireballs,
    frames_left,
    guard,
    on_rivets,
    walk,
)
from killscreen.dkong_route import PLAYING, State
from killscreen.env import KillscreenEnv

ROOT = "planner"
HORIZON = 40
SETTLE = 15  # further steps a try gets to end on a floor or a ladder
REPLAN_EVERY = 5
KEEP = 4
RETRIES = 3
# The plain walk is taken without a search if every try of it lived and gained this many frames,
# 0.6 of walking the whole horizon.
QUICK = 0.6 * 4 * HORIZON
DEATH = 4000.0

WALK = "walk"
MOVES = (WALK, WALK, "noop", "left", "right", "left", "right")
MOVES += ("jump_left", "jump_right", "jump", "up", "down")
STYLES: tuple[Style, ...] = (("on", 0), ("jump", 20), ("jump", 26), ("jump", 32))
STYLES += (("wait", 36), ("wait", 50), ("flee", 36), ("flee", 50))

# The one-byte fields a try needs. Reading the whole state every step is slower.
FIELDS = ("mario_alive", "mario_x", "mario_y", "mario_on_ladder", "mario_jumping", "mario_hammer")
FIELDS += ("step", "lives", "rivets_left", *(f"rivet_{i}_present" for i in range(8)))
FIELDS += tuple(key for fireball in FIREBALLS for key in fireball)

Plan = tuple[Style, int | None, list[str]]


def plan_move(move: str, plan: Plan, state: State, before: State | None, last: str) -> str:
    style, goal, _ = plan
    if move == WALK:
        return guard(walk(state, before, style, goal), state, before, last, NARROW)
    return guard(move, state, before, last, WIDE)


class RivetPlanner:
    """Plans for one env. Call `choose` before each step, while Mario is in play. With
    `sees_luck` off each try writes a random number of its own, where the game's would tell it
    which way the fireballs will go."""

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
        self.plan: Plan = (PLAIN, None, [])
        self.before: State | None = None
        self.age = 0
        # What each first move was worth, for the choice just made; None between plans.
        self.scores: dict[str, float] | None = None

    def choose(self, last_action: int) -> int:
        """Action to hold next; `last_action` is the one the env last ran."""
        state = self.env.last_state
        if not on_rivets(state):
            raise ValueError("the planner only knows the rivet screen, with Mario in play")
        last = self.game.actions[last_action].name
        self.scores = None
        if self.age % REPLAN_EVERY == 0:
            self.plan = self._plan(state, last)
        move = self._first_move(self.plan, state, last)
        style, goal, moves = self.plan
        self.plan = (style, goal, moves[1:])
        self.before = state
        self.age += 1
        return self.index[move]

    def _first_move(self, plan: Plan, state: State, last: str) -> str:
        return plan_move(plan[2][0] if plan[2] else WALK, plan, state, self.before, last)

    def _plan(self, state: State, last: str) -> Plan:
        self.env._bridge.save_state(ROOT)
        plain: Plan = (PLAIN, None, [])
        values = [self._play(plain, last, state) for _ in range(RETRIES + 1)]
        worth = [(sum(values) / len(values), plain)]
        safe = min(values) > -frames_left(state) - DEATH
        if not (safe and worth[0][0] + frames_left(state) > QUICK and not self._in_line(state)):
            worth = self._search(state, last, (plain, values))
        self._rewind(last)
        self.scores = {}
        for value, plan in worth:
            move = self._first_move(plan, state, last)
            self.scores[move] = max(value, self.scores.get(move, value))
        return max(worth, key=lambda w: w[0])[1]

    def _in_line(self, state: State) -> bool:
        """Whether a fireball is straight above or below Mario, a floor away at most."""
        x, y = state["mario_x"], state["mario_y"]
        return any(fx == x and abs(fy - y) <= 44 for fx, fy in fireballs(state))

    def _search(
        self, state: State, last: str, plain: tuple[Plan, list[float]]
    ) -> list[tuple[float, Plan]]:
        """The best plans with their mean worth. The field is halved twice: every plan gets one
        try, the better ones three, and the best all."""
        plans = [
            self.plan,
            (("on", 0), None, []),
            (("wait", 40), None, []),
            (("flee", 40), None, []),
        ]
        plans += [self._draw(state) for _ in range(self.plans)]
        tries = [plain] + [(plan, [self._play(plan, last, state)]) for plan in plans]
        for keep, times in ((2 * KEEP, RETRIES), (KEEP, RETRIES + 1)):
            tries.sort(key=lambda t: sum(t[1]) / len(t[1]), reverse=True)
            tries = tries[:keep]
            for plan, values in tries:
                values += [self._play(plan, last, state) for _ in range(times - len(values))]
        return [(sum(values) / len(values), plan) for plan, values in tries]

    def _draw(self, state: State) -> Plan:
        moves: list[str] = []
        for _ in range(self.rng.randint(0, 4)):
            moves += [self.rng.choice(MOVES)] * self.rng.randint(1, 10)
        rivets = [i for i in range(8) if state[f"rivet_{i}_present"]]
        goal = self.rng.choice(rivets) if self.rng.random() < 0.4 else None
        return self.rng.choice(STYLES), goal, moves

    def _rewind(self, last: str) -> None:
        """Back to the saved state. A load runs one frame with the input left held:
        hold the live game's last action, not the end of some other try."""
        bridge = self.env._bridge
        bridge.step(self.game.action_input_string(last), 1, pixels=False)
        bridge.load_state(ROOT)

    def _play(self, plan: Plan, last: str, start: State) -> float:
        """Play a plan from the saved state and score it: few frames left, away from fireballs,
        without a hammer, and alive."""
        env, moves = self.env, plan[2]
        self._rewind(last)
        if not self.sees_luck:
            env._bridge.write({RANDOM: self.rng.randrange(256)})
        state, before = start, None
        for step in range(HORIZON + SETTLE):
            on_floor = state["mario_y"] in FLOOR_Y and not state["mario_jumping"]
            if step >= HORIZON and (state["mario_on_ladder"] or on_floor):
                break
            move = plan_move(moves[step] if step < len(moves) else WALK, plan, state, before, last)
            before = state
            if self.rng.random() >= env.sticky_action_prob:
                last = move
            values, _, _ = env._bridge.step(
                self.game.action_input_string(last), env.frame_skip, reads=self.reads, pixels=False
            )
            state = dict(zip(FIELDS, values, strict=True))
            if state["rivets_left"] == 0:
                return 4000.0 - 4 * (step + 1)
            if (
                not state["mario_alive"]
                or state["step"] != PLAYING
                or state["lives"] < start["lives"]
            ):
                return -frames_left(start) - DEATH
        x, y = state["mario_x"], state["mario_y"]
        nearest = min((abs(fx - x) + 2 * abs(fy - y) for fx, fy in fireballs(state)), default=40)
        return -frames_left(state) - max(0, 40 - nearest) - 200 * (state["mario_hammer"] > 0)
