"""Pick Mario's next move on the elevator screen by playing plans ahead in MAME.

Like killscreen.dkong_rivet_planner. A plan is a way to treat fireballs, how low to jump to the
down lift from, and a few set moves, after which the plain way of killscreen.dkong_elevator_route
is walked. The two ledges in GATES are out of every enemy's reach: Mario waits there until the
way beyond comes out well in enough of the tries. From level 4 on he is taken over the top ledge
by killscreen.dkong_elevator_crossing, in the game and in the tries.
"""

from __future__ import annotations

import random

from killscreen.dkong_elevator_crossing import ENTRIES, FIRST_X, FROM_LEVEL, SHOWS_AT, Crossing
from killscreen.dkong_elevator_route import (
    CLEARED_STEP,
    ELEVATOR_SCREEN,
    FIREBALLS,
    JUMP,
    LEDGES,
    LIFTS,
    SPRINGS,
    TABLE_LOW,
    fireballs,
    frames_left,
    guard,
    ledge_at,
    next_move,
    on_elevators,
    springs,
)
from killscreen.dkong_planner import RANDOM
from killscreen.dkong_route import PLAYING, State
from killscreen.env import KillscreenEnv

ROOT = "planner"
HORIZON = 40
SETTLE = 15  # further steps a try gets to end on his feet
REPLAN_EVERY = 5  # steps between plans after a search, and while the plain way is safe
CALM_EVERY = 8
KEEP = 3
RETRIES = 3
# The plain way is taken without a search if every try of it lived and gained this many frames.
QUICK = 8.0
# How much better another plan must be than the plain way. Small differences are chance, and
# following them he misses one lift after another.
FAVOUR = 40.0
DEATH = 4000.0

WALK = "walk"
MOVES = (WALK, WALK, "noop", "noop", "noop", "left", "right")
MOVES += ("jump_left", "jump_right", "jump", "up", "down")
# How to treat a fireball ahead: by the plain way's own rules, not at all, or jump it, wait for
# it or back off once it is within so many pixels. ("go", x) stays at x.
Style = tuple[str, int]
PASS: Style = ("pass", 0)
STYLES: tuple[Style, ...] = (PASS, PASS, ("on", 0), ("jump", 20), ("jump", 26), ("jump", 32))
STYLES += (("wait", 30), ("wait", 45), ("flee", 36))
# A style, the `late` of next_move, and set moves.
Plan = tuple[Style, int, list[str]]

# For each of the safe ledges, how many steps to play ahead and the ways to try.
GATES: dict[str, tuple[int, tuple[tuple[Style, int], ...]]] = {
    "A1": (80, ((PASS, 0), (PASS, 6), (PASS, 12))),
    "R5": (75, ((PASS, 0), (("on", 0), 0), (("flee", 36), 0))),
}
GATE_TRIES = 8
MOST_BAD = 7  # tries that may fail in the end; one more is let pass every 10 waits
LEAVE_FOR = 6  # steps before the next plan, so that he is off the ledge

# The one-byte fields a try needs. Reading the whole state every step is slower.
FIELDS = ("mario_alive", "mario_x", "mario_y", "mario_on_ladder", "mario_jumping")
FIELDS += ("mario_on_lift", "step", "lives", "screen", "level")
FIELDS += tuple(key for things in (FIREBALLS, SPRINGS, LIFTS) for thing in things for key in thing)


def past_gate(name: str, state: State) -> bool:
    return state["mario_x"] >= 108 if name == "A1" else state["mario_y"] <= 136


def walk(state: State, before: State | None, style: Style, late: int) -> str:
    """Next move of the plain way, treating fireballs as `style` says."""
    how, reach = style
    x, y = state["mario_x"], state["mario_y"]
    climbing, jumping = state["mario_on_ladder"], state["mario_jumping"]
    if how == "go" and not (climbing or jumping or state["mario_on_lift"]):
        return "noop" if abs(x - reach) <= 2 else "right" if x < reach else "left"
    move = next_move(state, before, late=late, mind_fire=how == "pass")
    if how in ("on", "pass", "go") or jumping:
        return move
    if climbing:
        for fx, fy in fireballs(state):
            if abs(fx - x) <= 24 and abs(fy - y) <= 36:
                if move == "up" and fy < y - 1:
                    return "down"
                if move == "down" and fy > y + 1:
                    return "up"
        return move
    if move.startswith("jump_") and how != "jump":
        land = x + (JUMP if move == "jump_right" else -JUMP)
        if any(abs(fx - land) <= 20 and abs(fy - y) <= 20 for fx, fy in fireballs(state)):
            return "noop"
    for status, fire_x, fire_y in FIREBALLS:
        fx, fy = state[fire_x], state[fire_y]
        if not state[status] or abs(fy - y) > 14 or abs(fx - x) > reach:
            continue
        side, other = ("right", "left") if fx >= x else ("left", "right")
        if how == "jump":
            if before is None or abs(fx - x) < abs(before[fire_x] - before["mario_x"]):
                return "jump_" + side
        elif how == "flee":
            return other
        elif move.endswith(side):
            return "noop"
    return move


def plan_move(move: str, plan: Plan, state: State, before: State | None, last: str) -> str:
    style, late, _ = plan
    return guard(walk(state, before, style, late) if move == WALK else move, state, last)


class ElevatorPlanner:
    """Plans for one env. Call `choose` before each step, while Mario is in play. With
    `sees_luck` off each try writes a random number of its own, where the game's would tell it
    how the fireballs turn and where the next spring comes in. From level 4 on it also draws anew
    where a spring that does not show yet came in."""

    # What killscreen.dkong_conveyor_planner has its own of.
    fields, gates, quick = FIELDS, GATES, QUICK
    in_play = staticmethod(on_elevators)
    floor_at = staticmethod(ledge_at)
    frames_left = staticmethod(frames_left)

    def __init__(
        self, env: KillscreenEnv, *, seed: int, plans: int = 9, sees_luck: bool = True
    ) -> None:
        self.env, self.game = env, env.game
        self.rng = random.Random(seed)
        self.plans = plans
        self.sees_luck = sees_luck
        self.index = {a.name: i for i, a in enumerate(self.game.actions)}
        self.inputs = {name: self.game.action_input_string(name) for name in self.index}
        self.reads = [spec for key in self.fields for spec in self.game.ram[key].read_specs()]
        self.forget()

    def forget(self) -> None:
        """Drop the plan, when a life ends."""
        self.plan: Plan = (PASS, 0, [])
        self.before: State | None = None
        self.due = 0  # steps until the next plan
        self.way = (PASS, 0)  # how the last gate was left, kept for what follows it
        self.waited = 0  # plans made at a gate without leaving
        self.expected = {"noop"}
        # What each first move was worth, for the choice just made; None between plans.
        self.scores: dict[str, float] | None = None
        self.crossing = Crossing()

    def choose(self, last_action: int) -> int:
        """Action to hold next; `last_action` is the one the env last ran."""
        state = self.env.last_state
        if not self.in_play(state):
            raise ValueError("the planner only knows its own screen, with Mario in play")
        last = self.game.actions[last_action].name
        self.scores = self.crossing.worths(state, last)
        if self.scores:
            move = max(self.scores, key=self.scores.__getitem__)
            self.due, self.before, self.expected = 0, state, {last, move}
            return self.index[move]
        # A move that was neither the plan's nor a repeat was somebody else's: plan again.
        if self.due <= 0 or last not in self.expected:
            self.plan = self._plan(state, last)
        self.due -= 1
        move = self._first_move(self.plan, state, last)
        style, late, moves = self.plan
        self.plan = (style, late, moves[1:])
        self.before = state
        self.expected = {last, move}
        return self.index[move]

    def plan_move(
        self, move: str, plan: Plan, state: State, before: State | None, last: str
    ) -> str:
        worths = self.crossing.worths(state, last)
        if worths and move == WALK:
            return max(worths, key=worths.__getitem__)
        return plan_move(move, plan, state, before, last)

    def _first_move(self, plan: Plan, state: State, last: str) -> str:
        return self.plan_move(plan[2][0] if plan[2] else WALK, plan, state, self.before, last)

    def _plan(self, state: State, last: str) -> Plan:
        self.env._bridge.save_state(ROOT)
        name = None
        if not (state["mario_on_ladder"] or state["mario_jumping"] or state["mario_on_lift"]):
            name = self.floor_at(state["mario_x"], state["mario_y"])
        if name in self.gates:
            worth = self._gate(name, state, last)
        else:
            self.waited = 0
            worth = self._search(name, state, last)
        self._rewind(last)
        self.crossing.forget()  # it followed the last try
        self.scores = {}
        for value, plan in worth:
            move = self._first_move(plan, state, last)
            self.scores[move] = max(value, self.scores.get(move, value))
        return worth[0][1]

    def _gate(self, name: str, state: State, last: str) -> list[tuple[float, Plan]]:
        """Leave a safe ledge only when the plain way beyond it comes out well: the ways that
        do, best first, or to wait."""
        steps, ways = self.gates[name]
        allowed = min(MOST_BAD, self.waited // 10)
        good = []
        for style, late in ways:
            plan: Plan = (style, late, [])
            values, bad = [], 0
            while len(values) < GATE_TRIES and bad <= allowed:
                value, lived, end = self._play(plan, last, state, steps)
                values.append(value)
                bad += not (lived and past_gate(name, end))
            if bad <= allowed:
                good.append((sum(values) / len(values), plan))
        if not good:
            self.waited += 1
            self.due = 2
            return [(-self.frames_left(state), (PASS, 0, ["noop"] * 2))]
        good.sort(key=lambda w: w[0], reverse=True)
        style, late, _ = good[0][1]
        self.way, self.waited, self.due = (style, late), 0, LEAVE_FOR
        return good

    def _search(self, name: str | None, state: State, last: str) -> list[tuple[float, Plan]]:
        """The best plans with their mean worth, best first. The plain way is tried alone first.
        After that the field is cut twice: every plan gets one try, the better ones three, and
        the best all."""
        plain: Plan = (*self.way, [])
        tries = [self._play(plain, last, state, HORIZON) for _ in range(RETRIES + 1)]
        values = [value for value, _, _ in tries]
        mean = sum(values) / len(values)
        if all(lived for _, lived, _ in tries) and mean + self.frames_left(state) > self.quick:
            self.due = CALM_EVERY
            return [(mean, plain)]
        self.due = REPLAN_EVERY
        field = [(plain, values)]
        for plan in self._plans(name, state):
            field.append((plan, [self._play(plan, last, state, HORIZON)[0]]))

        def worth(entry: tuple[Plan, list[float]]) -> float:
            plan, values = entry
            return sum(values) / len(values) + (FAVOUR if plan == plain else 0)

        for keep, times in ((2 * KEEP, RETRIES), (KEEP, RETRIES + 1)):
            field = sorted(field, key=worth, reverse=True)[:keep]
            for plan, values in field:
                values += [
                    self._play(plan, last, state, HORIZON)[0] for _ in range(times - len(values))
                ]
        field.sort(key=worth, reverse=True)
        return [(sum(values) / len(values), plan) for plan, values in field]

    def _plans(self, name: str | None, state: State) -> list[Plan]:
        x, y = state["mario_x"], state["mario_y"]
        plans: list[Plan] = [self.plan, (("on", 0), 0, []), (("wait", 30), 0, []), (PASS, 6, [])]
        plans += [(self.rng.choice(STYLES), 0, ["noop"] * steps) for steps in (5, 12)]
        if name:  # keep clear of what comes up a ladder, which no other plan does for long
            _, low, high = LEDGES[name]
            plans += [(("go", to), 0, []) for to in (low + 8, high - 8)]
        near = any(abs(fx - x) + abs(fy - y) < 70 for fx, fy in fireballs(state))
        if near and not state["mario_jumping"] and not state["mario_on_lift"]:
            # The moments to jump over a fireball are few: try them on purpose.
            for steps in (0, 3, 6, 10):
                jump = self.rng.choice(("jump_left", "jump_right"))
                plans.append((("on", 0), 0, [self.rng.choice((WALK, "noop"))] * steps + [jump]))
            plans.append((("flee", 60), 0, []))
        return plans + [self._draw() for _ in range(self.plans * (2 if near else 1))]

    def _draw(self) -> Plan:
        moves: list[str] = []
        for _ in range(self.rng.randint(0, 4)):
            moves += [self.rng.choice(MOVES)] * self.rng.randint(1, 10)
        return self.rng.choice(STYLES), self.rng.choice((0, 0, 6, 12)), moves

    def _rewind(self, last: str) -> None:
        """Back to the saved state. A load runs one frame with the input left held:
        hold the live game's last action, not the end of some other try."""
        bridge = self.env._bridge
        bridge.step(self.inputs[last], 1, pixels=False)
        bridge.load_state(ROOT)

    def _hidden_springs(self, start: State) -> dict[int, int]:
        """Writes that move each spring not to be seen yet to another place it can be in."""
        writes = {}
        if start["screen"] != ELEVATOR_SCREEN or start["level"] < FROM_LEVEL:
            return writes
        shown = springs(start)
        for slot, (on, x, _, arc) in enumerate(SPRINGS):
            age = start[arc] - TABLE_LOW
            if start[on] and slot not in shown and 2 * age < SHOWS_AT:
                entry = self.rng.randrange(min(ENTRIES, SHOWS_AT - 2 * age))
                # The load ran a frame.
                writes[self.game.ram[x].address] = (FIRST_X + entry + 2 * (age + 1)) % 256
        return writes

    def _play(self, plan: Plan, last: str, start: State, horizon: int) -> tuple[float, bool, State]:
        """Play a plan from the saved state: its worth, which is less the more frames are left,
        whether Mario lived, and the state it ended in."""
        env, moves = self.env, plan[2]
        self._rewind(last)
        if not self.sees_luck:
            env._bridge.write({RANDOM: self.rng.randrange(256)} | self._hidden_springs(start))
        self.crossing.forget()
        state, before = start, self.before
        for step in range(horizon + SETTLE):
            if step >= horizon and not state["mario_jumping"]:
                break
            move = moves[step] if step < len(moves) else WALK
            move = self.plan_move(move, plan, state, before, last)
            before = state
            if self.rng.random() >= env.sticky_action_prob:
                last = move
            values, _, _ = env._bridge.step(
                self.inputs[last], env.frame_skip, reads=self.reads, pixels=False
            )
            state = dict(zip(self.fields, values, strict=True))
            if state["step"] == CLEARED_STEP:
                return 1000.0 - 4 * (step + 1), True, state
            if (
                not state["mario_alive"]
                or state["step"] != PLAYING
                or state["lives"] < start["lives"]
            ):
                return -self.frames_left(start) - DEATH + 10 * (step + 1), False, state
        return -self.frames_left(state), True, state
