"""Pick Mario's next move on the conveyor screen by playing plans ahead in MAME.

The search is that of killscreen.dkong_elevator_planner. The plans come from the forecast, which
is too slow to run inside a try, and from chance; after its set moves a try walks a simpler way.
"""

from __future__ import annotations

from killscreen.dkong_conveyor_forecast import (
    PLANS,
    FireWatch,
    forecast,
    pies,
    worth,
)
from killscreen.dkong_conveyor_forecast import WAY as WAY_ON
from killscreen.dkong_conveyor_route import (
    FLOORS,
    PIES,
    floor_at,
    frames_left,
    guard,
    on_conveyors,
    way_on,
)
from killscreen.dkong_elevator_planner import PASS, WALK, ElevatorPlanner, Plan, Style
from killscreen.dkong_rivet_route import FIREBALLS, fireballs
from killscreen.dkong_route import State

FIELDS = ("mario_alive", "mario_x", "mario_y", "mario_on_ladder", "mario_jumping")
FIELDS += ("step", "lives", "screen", "belt_way", "belt_count")
FIELDS += tuple(f"side_ladder_{i}_{part}" for i in range(2) for part in ("phase", "count", "y"))
FIELDS += tuple(key for things in (FIREBALLS, PIES) for thing in things for key in thing)

FORECAST_PLANS = 6
# A jump toward a pie that comes the other way clears it from this many pixels off.
PIE_JUMP = (17, 24)


def walk(state: State, before: State | None, style: Style, second: bool) -> str:
    """The way up with pies jumped, treating fireballs as `style` says."""
    how, reach = style
    x, y = state["mario_x"], state["mario_y"]
    if how == "go" and not (state["mario_on_ladder"] or state["mario_jumping"]):
        return "noop" if abs(x - reach) <= 2 else "right" if x < reach else "left"
    move = way_on(state, second)
    if state["mario_jumping"]:
        return move
    if state["mario_on_ladder"]:
        above = any(abs(fx - x) <= 10 and 0 < y - fy <= 30 for fx, fy in fireballs(state))
        return "down" if above and how != "on" else move
    if before is not None:
        came = {i: before[at] for i, (on, at, _) in enumerate(PIES) if before[on]}
        for i, (on, pie_x, pie_y) in enumerate(PIES):
            away = state[pie_x] - x
            if state[on] and i in came and 0 <= state[pie_y] - y <= 8:
                nearing = (state[pie_x] - came[i]) * away < 0
                if nearing and PIE_JUMP[0] <= abs(away) <= PIE_JUMP[1]:
                    return "jump_right" if away > 0 else "jump_left"
    if how in ("on", "go"):
        return move
    for on, fire_x, fire_y in FIREBALLS:
        away = state[fire_x] - x
        if not state[on] or abs(state[fire_y] - y) > 14:
            continue
        side, other = ("right", "left") if away >= 0 else ("left", "right")
        nearing = before is None or abs(away) < abs(before[fire_x] - before["mario_x"])
        if how in ("pass", "jump") and nearing and 18 <= abs(away) <= max(reach, 28):
            return "jump_" + side
        if how == "flee" and abs(away) <= reach:
            return other
        if how == "wait" and abs(away) <= reach and move.endswith(side):
            return "noop"
    return move


def plan_move(move: str, plan: Plan, state: State, before: State | None, last: str) -> str:
    style, second, _ = plan
    if move == WALK:
        move = walk(state, before, style, bool(second))
    elif move == "jump_on":
        on = way_on(state, bool(second))
        move = on if on.startswith("jump") else {"left": "jump_left"}.get(on, "jump_right")
    return guard(move, state, last)


class ConveyorPlanner(ElevatorPlanner):
    fields, gates, quick = FIELDS, {}, 48.0
    in_play = staticmethod(on_conveyors)
    floor_at = staticmethod(floor_at)
    frames_left = staticmethod(frames_left)
    plan_move = staticmethod(plan_move)

    def forget(self) -> None:
        super().forget()
        self.watch = FireWatch()

    def choose(self, last_action: int) -> int:
        self.fires = self.watch.observe(self.env.last_state)
        return super().choose(last_action)

    def _plans(self, name: str | None, state: State) -> list[Plan]:
        ahead = worth(forecast(state, self.fires))
        plans: list[Plan] = [self.plan, (("on", 0), 0, []), (("wait", 30), 0, [])]
        best = sorted(zip(ahead, PLANS, strict=True), reverse=True)[:FORECAST_PLANS]
        for _, plan in best:
            moves = [WALK if move == WAY_ON else move for move in PLANS[plan]]
            plans.append((self.rng.choice((PASS, ("on", 0))), int(plan == "other"), moves))
        if name:  # keep clear of what comes up a ladder, which no other plan does for long
            _, low, high = FLOORS[name]
            plans += [(("go", to), 0, []) for to in (low + 8, high - 8)]
        x, y = state["mario_x"], state["mario_y"]
        things = fireballs(state) + pies(state)
        if not state["mario_jumping"] and any(abs(a - x) + abs(b - y) < 70 for a, b in things):
            for steps in (3, 6, 10):
                jump = self.rng.choice(("jump_left", "jump_right"))
                plans.append((("on", 0), 0, [self.rng.choice((WALK, "noop"))] * steps + [jump]))
        return plans + [self._draw() for _ in range(self.plans)]

    def _draw(self) -> Plan:
        style, _, moves = super()._draw()
        return style, int(self.rng.random() < 0.2), moves
