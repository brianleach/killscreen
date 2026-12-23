"""What a policy sees on Donkey Kong's conveyor screen: a float vector worked out from the state.

All of it is on the screen, or follows from what was: the belts and side ladders keep to regular
times, but for how long a ladder stays down, and that is not in the view. Pies that RAM holds
before they show are left out, and so are the next turns of the fireballs, which the forecast
tells from how they moved.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkong_conveyor_forecast import (
    HORIZON,
    PLAN_NAMES,
    FireWatch,
    forecast,
    pies,
    rule_move,
    worth,
)
from killscreen.dkong_conveyor_route import (
    FLOORS,
    LADDERS,
    OPEN,
    PIES,
    Way,
    belt,
    floor_at,
    frames_left,
    ladder_at,
    lower_belt,
    on_conveyors,
    way_on,
)
from killscreen.dkong_rivet_forecast import DOWN, LEFT, LEFT_SLOW, RIGHT, UP
from killscreen.dkong_rivet_route import MOVES
from killscreen.dkong_route import State
from killscreen.features import _part, _things

FIRES = 5
WAYS = (LEFT_SLOW, RIGHT, LEFT, DOWN, UP)
# The parts of the view, in order, with their number of values. Checkpoints depend on the
# meaning and order of the values, and a net reads only as many as it was trained with: add
# new ones as a part at the end, and older nets still play. PLANS of the forecast are values too.
PARTS = (
    ("mario", 40),
    ("room", 10),
    ("belts", 24),
    ("pies", 12 * len(PIES)),
    ("fireballs", 17 * FIRES),
    ("plans", 5 * len(PLAN_NAMES)),
    ("route", 26),
)


def conveyor_feature_count() -> int:
    return sum(width for _, width in PARTS)


def _scales(value: float, *sizes: float) -> list[float]:
    return [_part(value, size) for size in sizes]


class ConveyorView:
    """Call `forget` when a game starts, then `observe` once per step with the move the game was
    last given. The view is all zeros while Mario cannot be moved."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.before: State | None = None
        self.watch = FireWatch()

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_conveyors(state):
            self.forget()
            return np.zeros(conveyor_feature_count(), dtype=np.float32)
        self.state, self.last = state, last
        self.x, self.y = state["mario_x"], state["mario_y"]
        self.jumping = bool(state["mario_jumping"])
        climbing = bool(state["mario_on_ladder"])
        self.here = None if climbing or self.jumping else floor_at(self.x, self.y)
        self.ladder = ladder_at(self.x, self.y) if climbing else None
        self.fires = self.watch.observe(state)
        values: list[float] = []
        for part, _ in PARTS:
            values += getattr(self, f"_{part}")()
        self.before = state
        return np.array(values, dtype=np.float32)

    def _mario(self) -> list[float]:
        state, before = self.state, self.before
        drift = state["mario_jump_dx"] if self.jumping else 0
        return [
            *(float(self.here == name) for name in FLOORS),
            *(float(self.ladder == other) for other in LADDERS),
            float(self.jumping),
            self.x / 255,
            self.y / 255,
            _part(state["mario_jump_frames"] if self.jumping else 0, 42),
            (-1.0 if drift & 0x8000 else 1.0) if drift else 0.0,
            state["mario_landing"] / 4,
            _part(self.x - before["mario_x"] if before else 0, 6),
            _part(self.y - before["mario_y"] if before else 0, 10),
            *(float(self.last == move) for move in MOVES),
            state["bonus_left"] / 80,
            state["difficulty"] / 5,
            float(state["mario_x"] < 128),
            float(before is None),
        ]

    def _room(self) -> list[float]:
        """How far he can walk to each side, and climb up and down."""
        values: list[float] = []
        if self.here:
            _, low, high = FLOORS[self.here]
            for side, room in ((-1, self.x - low), (1, high - self.x)):
                values += [float((self.here, side) in OPEN), *_scales(room, 80, 32, 8)]
        else:
            values += [0.0] * 8
        if not self.ladder:
            return values + [0.0, 0.0]
        _, foot, top = self.ladder
        up, down = self.y - FLOORS[top][0], FLOORS[foot][0] - self.y
        return values + [_part(up, 40), _part(down, 40)]

    def _belts(self) -> list[float]:
        """The lower belt and what carries Mario, then each side ladder: its phase, where its
        end is, when it sinks, and the wait there for him now and a little later."""
        state, way = self.state, Way(self.state)
        values = [
            float(lower_belt(state)),
            state["belt_count"] / 255,
            float(state["belt_count"] < 30),
            float(belt(self.here, lower_belt(state))),
        ]
        for slot in range(2):
            phase, count, y = way.ladders[slot]
            values += [float(phase == other) for other in range(4)]
            values += [(y - 104) / 16, count / 128]
            values += [_part(way.wait(slot, now), 300) for now in (0, 40, 100, 200)]
        return values

    def _pies(self) -> list[float]:
        """The pies, nearest first and those on his belt before the others."""
        shown = pies(self.state)
        things = [
            thing
            for thing in _things(self.state, self.before, list(PIES))
            if (thing.x, thing.y) in shown
        ]
        x, y = self.x, self.y
        things.sort(key=lambda t: (not 0 <= t.y - y <= 24, abs(t.x - x)))
        values: list[float] = []
        for pie in things:
            away, below = pie.x - x, pie.y - y
            same = 0 <= below <= 24
            values += [1.0, pie.x / 255, *_scales(away, 120, 40, 16), *_scales(below, 120, 32)]
            values += [_part(pie.dx, 4), float(same), float(same and away * pie.dx < 0)]
            values += [float(abs(away) <= 12), float(same and 17 <= abs(away) <= 24)]
        return values + [0.0] * (12 * (len(PIES) - len(things)))

    def _fireballs(self) -> list[float]:
        x, y = self.x, self.y
        fires = sorted(self.fires, key=lambda f: abs(f.x - x) + 2 * abs(f.y - y))
        values: list[float] = []
        for fire in fires:
            away, below = fire.x - x, fire.y - y
            level = abs(below) <= 14
            odds = dict(fire.ways)
            leftward = odds.get(LEFT, 0) + odds.get(LEFT_SLOW, 0)
            nearing = odds.get(RIGHT, 0) if away < 0 else leftward
            values += [1.0, fire.x / 255, fire.y / 255]
            values += [*_scales(away, 120, 32, 12), *_scales(below, 120, 32, 10)]
            values += [float(level), nearing * level, float(abs(away) <= 10)]
            values += [odds.get(way, 0.0) for way in WAYS]
        return values + [0.0] * (17 * (FIRES - len(fires)))

    def _plans(self) -> list[float]:
        """What each of the forecast's plans leads to, and which comes out best."""
        self.ahead = forecast(self.state, self.fires)
        value = worth(self.ahead)
        gain = self.ahead.cost[0] - self.ahead.cost
        values: list[float] = []
        for i in range(len(PLAN_NAMES)):
            values += [float(self.ahead.soon[i]), float(self.ahead.late[i])]
            values += [float(self.ahead.first[i]) / HORIZON, _part(float(gain[i]), 100)]
            values.append(float(i == value.argmax()))
        return values

    def _route(self) -> list[float]:
        """The frames left, then the next move by the forecast's rules, of the way up, and by
        its second-best ladder or gap."""
        moves = (
            rule_move(self.state, self.ahead, self.last),
            *(way_on(self.state, second) for second in (False, True)),
        )
        values = _scales(frames_left(self.state), 700, 200)
        return values + [float(move == name) for move in moves for name in MOVES]
