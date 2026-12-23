"""What a policy sees on Donkey Kong's rivet screen: a float vector worked out from the state."""

from __future__ import annotations

from itertools import accumulate

import numpy as np

from killscreen.dkong_rivet_forecast import (
    DOWN,
    HORIZON,
    LEFT,
    LEFT_SLOW,
    PLANS,
    RIGHT,
    UP,
    Fireball,
    Forecast,
    forecast,
    open_gaps,
    pace,
)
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
    Waited,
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
    ("records", 65),
    ("reach", 20),
    ("walkers", 4),
    ("spawn", 4),
    ("hammers", 10),
    ("waiting", 5),
    ("ways", 20),
    ("plans", 33),
    ("progress", 2),
    ("pace", 11),
    ("paced_ways", 10),
    ("paced_plans", 33),
)
# Where Mario jumps to take the hammers: x and floor, lower one first.
HAMMERS = ((36, 2), (124, 3))
RECORD = ("base", "way", "wait", "end", "frozen")
NEXT_PLAN = dict(zip(MOVES, MOVES, strict=True))
NEXT_PLAN |= {"noop": "stand", "left": "walk_left", "right": "walk_right"}
IDLE = 8  # moving less than so many pixels is standing still
NO_WAY = 9e9


def rivet_feature_counts() -> list[int]:
    """The number of values up to the end of each part, which older nets may stop at."""
    return list(accumulate(width for _, width in PARTS))


def rivet_feature_count() -> int:
    return rivet_feature_counts()[-1]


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
        self.spot: tuple[int, int] | None = None
        self.still = 0
        self.on_ground = 9  # steps since he was last in the air
        self.waited: Waited | None = None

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
        self.records = [
            Fireball(fire.x, *(state[f"fireball_{fire.slot}_{key}"] for key in RECORD))
            for fire in self.fires
        ]
        self._count_steps()
        values: list[float] = []
        for name, _ in PARTS:
            values += getattr(self, f"_{name}")()
        self.before = state
        return np.array(values, dtype=np.float32)

    def _count_steps(self) -> None:
        """Steps without moving, on the ground, and without progress."""
        moved = self.spot is None or max(
            abs(self.x - self.spot[0]), abs(self.y - self.spot[1]) if self.climbing else 0
        )
        if self.before is None or moved >= IDLE:
            self.spot, self.still = (self.x, self.y), 0
        else:
            self.still += 1
        self.on_ground = 0 if self.state["mario_jumping"] else self.on_ground + 1
        if self.waited is None:
            self.waited = Waited(self.state)
        else:
            self.waited.observe(self.state)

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

    def _records(self) -> list[float]:
        """What the game has noted for each fireball, nearest first: its way, when it picks
        another, its floor, and the end of its ladder."""
        ground = FLOOR_Y[self.floor]
        values: list[float] = []
        for x, base, way, wait, end, _ in self.records:
            left = way in (LEFT_SLOW, LEFT)
            values += [float(left), *(float(way == at) for at in (RIGHT, DOWN, UP))]
            values += [_part(wait, 43), float(wait <= 4), *_scales(base - self.y, 120, 32)]
            values.append(float(abs(base - ground) <= 3))
            values.append(float((left or way == RIGHT) and (x >= self.x) == left))
            values += [float(end > 0), _part(end - 8 - self.y, 120) if end else 0.0]
            values.append(float(end > 0 and abs(end - 8 - ground) <= 3))
        return values + [0.0] * 13 * (5 - len(self.records))

    def _cut_off(self, fire: Fireball) -> bool:
        """Whether an open gap lies between Mario and a fireball on his floor."""
        gaps = open_gaps(self.mask, self.floor)
        return any((fire.x - gap) * (self.x - gap) < 0 for gap in gaps)

    def _reach(self) -> list[float]:
        """For each fireball: whether it may come down a ladder, the floor it is on or climbs
        to, whether that is his, and whether a gap keeps it away."""
        values: list[float] = []
        for fire in self.records:
            on = floor_at(fire.base)
            walks = fire.way not in (DOWN, UP)
            to = floor_at(fire.end - 8) if fire.end and not walks else on
            values += [float(walks and on > 0 and fire.base <= self.y + 3), to / 4]
            values.append(float(to == self.floor))
            beside = walks and not self.climbing and on == self.floor
            values.append(float(beside and self._cut_off(fire)))
        return values + [0.0] * 4 * (5 - len(self.records))

    def _walkers(self) -> list[float]:
        """The nearest on each side that can walk to him along his floor."""
        free = [
            fire.x - self.x
            for fire in self.records
            if fire.way not in (DOWN, UP)
            and floor_at(fire.base) == self.floor
            and not self._cut_off(fire)
        ]
        values: list[float] = []
        for sign in (-1, 1):
            near = min((sign * away for away in free if sign * away >= 0), default=None)
            values += [float(near is not None), _part(250 if near is None else near, 120)]
        return values

    def _spawn(self) -> list[float]:
        """When the next fireball comes, and the side Mario is on, as it comes on the other."""
        room, clock = len(self.fires) < 5, self.state["frame_clock"]
        soon = float(room and clock <= 40)
        side = 1.0 if self.x < 128 else -1.0
        return [clock / 255 if room else 1.0, soon, side, len(self.fires) / 5]

    def _hammers(self) -> list[float]:
        values: list[float] = []
        for i, (at, floor) in enumerate(HAMMERS):
            there = bool(self.state[f"hammer_{i}_there"]) and not self.state[f"hammer_{i}_used"]
            values += [float(there), *_scales(at - self.x, 200, 32), (floor - self.floor) / 4]
            values.append(float(there and floor == self.floor and not self.climbing))
        return values

    def _waiting(self) -> list[float]:
        """How long he has stood still, and whether he can jump: the game jumps when the
        button goes down, not while it is held or as he lands."""
        held = self.last.startswith("jump") and not self.state["mario_jumping"]
        landing = self.on_ground <= 1 and not self.climbing
        still = _scales(self.still, 40, 200)
        return [*still, float(held), _part(self.on_ground, 4), float(landing)]

    def _ways(self) -> list[float]:
        """For each fireball: which way left it goes, as only way 2 takes ladders, and the odds
        and the first moment that it gets him where he stands. These and `_plans` take every
        fireball to be as fast as at difficulty 1, as nets were trained on; `_paced_ways` and
        `_paced_plans` give the same at the real speed."""
        self.ahead = forecast(self.state, [fire._replace(frozen=0) for fire in self.records], 1.0)
        values: list[float] = []
        for fire, (odds, first) in zip(self.records, self.ahead.standing, strict=True):
            values += [float(fire.way == LEFT_SLOW), float(fire.way == LEFT), odds]
            values.append(first / HORIZON)
        return values + [0.0, 0.0, 0.0, 1.0] * (5 - len(self.records))

    def _plans(self) -> list[float]:
        """The odds that each plan ends on a fireball within 12 and 24 steps and the first
        moment it could, then the same for the one the shortest way begins with."""
        return self._plan_rows(self.ahead)

    def _plan_rows(self, ahead: Forecast) -> list[float]:
        rows = np.stack([ahead.soon, ahead.late, ahead.first / HORIZON], axis=1)
        return [*rows.ravel(), *rows[PLANS.index(NEXT_PLAN[next_move(self.state)])]]

    def _progress(self) -> list[float]:
        return _scales(self.waited.steps, 40, 200)

    def _pace(self) -> list[float]:
        """How much faster than at difficulty 1 the fireballs are, and for each whether it
        stands still at the top of a ladder and for how long."""
        self.pace = pace(self.state["difficulty"])
        values = [self.pace - 1]
        for fire in self.records:
            values += [float(fire.frozen > 0), fire.frozen / 255]
        return values + [0.0] * 2 * (5 - len(self.records))

    def _paced_ways(self) -> list[float]:
        self.paced = self.ahead
        if self.pace > 1:
            self.paced = forecast(self.state, self.records, self.pace)
        values = [value for odds, first in self.paced.standing for value in (odds, first / HORIZON)]
        return values + [0.0, 1.0] * (5 - len(self.records))

    def _paced_plans(self) -> list[float]:
        return self._plan_rows(self.paced)
