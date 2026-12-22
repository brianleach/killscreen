"""What a policy sees on Donkey Kong's rivet screen: a float vector worked out from the state."""

from __future__ import annotations

import numpy as np

from killscreen.dkong_rivet_route import (
    DOWN_COST,
    FLOOR_HEIGHT,
    FLOOR_X,
    FLOOR_Y,
    JUMP,
    KONG,
    LADDERS,
    MOVES,
    RIVET_BIT,
    RIVET_X,
    STEP_COST,
    UP_COST,
    floor_at,
    floor_cost,
    frames_left,
    ladder_costs,
    ladder_floors,
    next_move,
    on_rivets,
    plain_walk,
    rivet_mask,
)
from killscreen.dkong_route import State
from killscreen.features import FIREBALLS, _part, _things

# The parts of the view, in order, with their number of values. Checkpoints depend on the
# meaning and order of the values, and a net reads only as many as it was trained with: add
# new ones as a part at the end, and older nets still play.
PARTS = (
    ("mario", 34),
    ("floor", 40),
    ("ladders", 26),
    ("route", 14),
    ("fireballs", 92),
    ("plain_walk", 8),
)
NO_WAY = 9e9


def rivet_feature_count() -> int:
    return sum(width for _, width in PARTS)


def _scales(value: float, *sizes: float) -> list[float]:
    return [_part(value, size) for size in sizes]


class RivetView:
    """Call `forget` when a game starts, then `observe` once per step with the move the game was
    last given. The view is all zeros while Mario cannot be moved."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.before: State | None = None
        self.hammer_steps = 0

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_rivets(state):
            self.forget()
            return np.zeros(rivet_feature_count(), dtype=np.float32)
        self.state, self.last = state, last
        self.x, self.y, self.mask = state["mario_x"], state["mario_y"], rivet_mask(state)
        self.climbing = bool(state["mario_on_ladder"])
        self.floor = ladder_floors(self.y)[0] if self.climbing else floor_at(self.y)
        self.dx = self.dy = 0
        if self.before:
            self.dx = self.x - self.before["mario_x"]
            self.dy = self.y - self.before["mario_y"]
        self.hammer_steps = self.hammer_steps + 1 if state["mario_hammer"] else 0
        self.left = min(frames_left(state), 5000)
        self.fires = sorted(
            _things(state, self.before, FIREBALLS),
            key=lambda fire: (abs(fire.x - self.x) + abs(fire.y - self.y), fire),
        )
        values: list[float] = []
        for name, _ in PARTS:
            values += getattr(self, f"_{name}")()
        self.before = state
        return np.array(values, dtype=np.float32)

    def _mario(self) -> list[float]:
        state = self.state
        jumping = bool(state["mario_jumping"])
        return [
            *(float(self.floor == i) for i in range(5)),
            self.x / 255,
            _part(FLOOR_Y[self.floor] - self.y, 40),
            float(self.climbing),
            float(jumping),
            _part(state["mario_jump_frames"] if jumping else 0, 42),
            float(bool(state["mario_past_apex"]) and jumping),
            _part(self.dx, 6),
            _part(self.dy, 10),
            float(bool(state["mario_hammer"])),
            _part(self.hammer_steps, 150),
            *(float(self.last == move) for move in MOVES),
            *(float(self.mask >> i & 1) for i in range(8)),
            state["rivets_left"] / 8,
            state["bonus_left"] / 50,
            float(state["bonus_left"] <= 8),
        ]

    def _floor(self) -> list[float]:
        """Gaps, rivets, the end of the floor and Kong, to the left and then to the right."""
        x, floor = self.x, self.floor
        low, high = FLOOR_X[floor]
        standing = {at: bool(self.mask >> RIVET_BIT[floor, at] & 1) for at in RIVET_X if floor}
        values: list[float] = []
        for sign in (-1, 1):
            for rivet in (False, True):
                ahead = [sign * (at - x) for at, there in standing.items() if there == rivet]
                near = min((away for away in ahead if away >= 0), default=None)
                values += [1.0, *_scales(near, 150, 32, 8)] if near is not None else [0, 1, 1, 1]
                if not rivet:
                    # Too near to stand by, near enough to jump, and where a jump comes down in it.
                    for first, last in ((0, 8), (0, 17), (18, 32)):
                        values.append(float(near is not None and first <= near <= last))
            room = high - x if sign > 0 else x - low
            values += _scales(room, 200, 32, 8)
            values += [float(floor >= 2 and room < 6), float(floor >= 2 and room < 24)]
            if floor == 4 and (sign > 0) == (x < 128):
                values += [1.0, *_scales(KONG[0] - x if x < 128 else x - KONG[1], 60, 12)]
            else:
                values += [0.0, 1.0, 1.0]
        return [*values, float(standing.get(x, False)), float(x in standing)]

    def _ladders(self) -> list[float]:
        """The ladders up and then down: whether one can be taken from here, and the nearest on
        each side with what taking it adds to the way and how near a fireball is to it."""
        x, floor = self.x, self.floor
        values: list[float] = []
        for ladders, to, cost in (
            (LADDERS[floor], floor + 1, UP_COST),
            (LADDERS[floor - 1] if floor else (), floor - 1, DOWN_COST),
        ):
            nearest = min(ladders, key=lambda at: abs(at - x), default=None)
            if nearest is None:
                values += [0.0, 1.0, 1.0]
            else:
                values += [float(-3 <= x - nearest <= 4), *_scales(nearest - x, 16, 4)]
            for sign in (-1, 1):
                at = min(
                    (at for at in ladders if sign * (at - x) >= 0),
                    key=lambda at: abs(at - x),
                    default=None,
                )
                if at is None:
                    values += [0.0, 1.0, 1.0, 1.0, 1.0]
                    continue
                way = STEP_COST * abs(at - x) + FLOOR_HEIGHT * cost
                extra = way + floor_cost(to, at, self.mask) - self.left
                middle = (FLOOR_Y[floor] + FLOOR_Y[to]) / 2
                danger = min(
                    (abs(f.x - at) + max(0, abs(f.y - middle) - 24) for f in self.fires),
                    default=99,
                )
                values += [1.0, _part(abs(at - x), 150), *_scales(extra, 100, 600)]
                values.append(_part(danger, 60))
        return values

    def _route(self) -> list[float]:
        """The next move, the frames left, and what each way costs over the best one: left and
        right on a floor, down and up on a ladder."""
        x, floor, mask = self.x, self.floor, self.mask
        move = next_move(self.state)
        values = [float(move == name) for name in MOVES] + _scales(self.left, 1500, 300)
        if self.climbing:
            return (
                values
                + [1.0, 1.0]
                + [_part(cost - self.left, 100) for cost in ladder_costs(x, self.y, mask)]
            )
        low, high = FLOOR_X[floor]
        left = floor_cost(floor, x - 1, mask) + STEP_COST if x > low else NO_WAY
        right = floor_cost(floor, x + 1, mask) + STEP_COST if x < high else NO_WAY
        return values + [_part(cost - self.left, 100) for cost in (left, right)] + [1.0, 1.0]

    def _fireballs(self) -> list[float]:
        """All five, nearest first, then the nearest on this floor on each side and whether a
        jump that way would come down on one."""
        x, y = self.x, self.y
        columns = LADDERS[self.floor] + (LADDERS[self.floor - 1] if self.floor else ())
        column = min(columns, key=lambda at: abs(at - x))
        values: list[float] = []
        for fire in self.fires:
            away, below = fire.x - x, fire.y - y
            level = abs(below) <= 14
            was = abs(self.before["mario_x"] - fire.x + fire.dx) if self.before else abs(away)
            values += [1.0, *_scales(away, 120, 32), *_scales(below, 120, 32)]
            values += [_part(fire.dx, 6), _part(fire.dy, 6), float(level)]
            values.append(float(abs(fire.x - column) <= 5 and abs(below) <= 48))
            values.append(float(min(abs(fire.y - floor_y) for floor_y in FLOOR_Y) > 10))
            values += [float(away * (fire.dx - self.dx) < 0), _part(abs(away) - was, 10)]
            values += [float(level and abs(away) <= reach) for reach in (20, 26, 36, 50)]
        values += [0.0] * 16 * (5 - len(self.fires))
        for sign in (-1, 1):
            beside = [f for f in self.fires if abs(f.y - y) <= 14 and sign * (f.x - x) >= 0]
            near = min(beside, key=lambda f: abs(f.x - x), default=None)
            if near is None:
                values += [0.0] * 5
            else:
                gap, closing = abs(near.x - x), -sign * (near.dx - self.dx)
                values += [1.0, *_scales(gap, 120, 32), _part(near.dx, 6)]
                values.append(_part(gap / closing if closing > 0.5 else 30, 30))
            land = x + sign * JUMP
            values.append(
                float(any(abs(f.x - land) <= 26 and -36 <= f.y - y <= 14 for f in self.fires))
            )
        return values

    def _plain_walk(self) -> list[float]:
        """The planner's move without a search."""
        move = plain_walk(self.state, self.before, self.last)
        return [float(move == name) for name in MOVES]
