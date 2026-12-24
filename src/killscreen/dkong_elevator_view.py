"""What a policy sees on Donkey Kong's elevator screen: a float vector worked out from the state.

All of it is on the screen, or follows from what was. A spring shows where it comes in, and its
bounces are the same every time. One that RAM holds before it shows is left out. The game picks a
fireball's next turn up to a step before it moves; the view leaves that out and goes by how the
fireballs moved. How often springs come hangs on `difficulty`, which a player knows from the
level and the time spent on the screen. The part on the way over the top ledge is worked out from
the same, and is zeros below level 4, where that way is not worked out.
"""

from __future__ import annotations

from itertools import accumulate

import numpy as np

from killscreen.dkong_elevator_crossing import MOVES as CROSSING_MOVES
from killscreen.dkong_elevator_crossing import Crossing
from killscreen.dkong_elevator_route import (
    DOWN_X,
    FIREBALLS,
    HIT_X,
    HIT_Y,
    JUMP,
    LADDERS,
    LEDGES,
    LIFT_REACH,
    SPRING_TOP,
    STRIDE,
    TO_B1,
    TO_B2,
    UP_X,
    WALLS,
    Path,
    frames_left,
    ladder_at,
    ledge_at,
    lift_heights,
    next_move,
    on_elevators,
    plain_walk,
    spring_path,
    springs,
)
from killscreen.dkong_rivet_route import MOVES
from killscreen.dkong_route import State
from killscreen.features import _part, _things

# The parts of the view, in order, with their number of values. Checkpoints depend on the
# meaning and order of the values, and a net reads only as many as it was trained with: add
# new ones as a part at the end, and older nets still play.
SHOWN = 4  # springs
PARTS = (
    ("mario", 52),
    ("room", 10),
    ("lifts", 34),
    ("springs", 2 + 12 * SHOWN),
    ("fireballs", 28),
    ("moves", 16),
    ("route", 18),
    ("crossing", 3 * len(CROSSING_MOVES)),
)
# Frames a move is followed for, to see whether a spring hits Mario.
AHEAD = 60
# How much less than the best move's worth counts as far off, on a wide and a narrow scale.
FAR_OFF = (0.1, 0.01)


def elevator_feature_counts() -> list[int]:
    """The number of values up to the end of each part, which older nets may stop at."""
    return list(accumulate(width for _, width in PARTS))


def elevator_feature_count() -> int:
    return elevator_feature_counts()[-1]


def _scales(value: float, *sizes: float) -> list[float]:
    return [_part(value, size) for size in sizes]


def _moved(x: int, y: int, move: str) -> Path:
    """Roughly where Mario is, frame by frame, if he keeps to a move."""
    sign = -1 if move.endswith("left") else 1 if move.endswith("right") else 0
    if move.startswith("jump"):
        air = [(x + sign * t / 2, y - 1.28 * t + 0.0305 * t * t) for t in range(1, 2 * JUMP + 1)]
        return air + [(x + sign * JUMP, y)] * (AHEAD - len(air))
    if sign:
        return [(x + sign * t * STRIDE / 4, y) for t in range(1, AHEAD + 1)]
    climb = {"up": -0.4, "down": 0.5}.get(move, 0)
    return [(x, y + climb * t) for t in range(1, AHEAD + 1)]


class ElevatorView:
    """Call `forget` when a game starts, then `observe` once per step with the move the game was
    last given. The view is all zeros while Mario cannot be moved."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.before: State | None = None
        self.here: str | None = None
        self.stayed = 0
        self.since_spring = 0
        self.crossing = Crossing()

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_elevators(state):
            self.forget()
            return np.zeros(elevator_feature_count(), dtype=np.float32)
        before = self.before
        self.state, self.last = state, last
        self.x, self.y = state["mario_x"], state["mario_y"]
        self.climbing = bool(state["mario_on_ladder"])
        self.jumping = bool(state["mario_jumping"])
        self.riding = bool(state["mario_on_lift"]) and not self.jumping
        standing = not (self.climbing or self.jumping or self.riding)
        name = ledge_at(self.x, self.y) if standing else None
        self.stayed = self.stayed + 1 if name and name == self.here else 0
        self.here = name
        came = before and springs(state).keys() - springs(before).keys()
        self.since_spring = 0 if came else self.since_spring + 1
        values: list[float] = []
        for part, _ in PARTS:
            values += getattr(self, f"_{part}")()
        self.before = state
        return np.array(values, dtype=np.float32)

    def _mario(self) -> list[float]:
        state, before = self.state, self.before
        ladder = ladder_at(self.x, self.y) if self.climbing else None
        drift = state["mario_jump_dx"] if self.jumping else 0
        return [
            *(float(self.here == name) for name in LEDGES),
            *(float(ladder == other) for other in LADDERS),
            float(self.climbing),
            float(self.jumping),
            float(self.riding),
            self.x / 255,
            self.y / 255,
            _part(state["mario_jump_frames"] if self.jumping else 0, 42),
            float(bool(state["mario_past_apex"]) and self.jumping),
            (-1.0 if drift & 0x8000 else 1.0) if drift else 0.0,
            state["mario_landing"] / 4,
            _part(self.x - before["mario_x"] if before else 0, 6),
            _part(self.y - before["mario_y"] if before else 0, 10),
            *(float(self.last == move) for move in MOVES),
            state["bonus_left"] / 80,
            float(state["bonus_left"] <= 8),
            _part(self.stayed, 60),
        ]

    def _room(self) -> list[float]:
        """How far he can walk to each side, and climb up and down."""
        x, y = self.x, self.y
        values: list[float] = []
        if self.here:
            _, low, high = LEDGES[self.here]
            for side, room in ((-1, x - low), (1, high - x)):
                values += [float((self.here, side) in WALLS), *_scales(room, 80, 32, 8)]
        elif self.riding:
            middle = UP_X if x < 87 else DOWN_X
            for side in (-1, 1):
                values += [0.0, *_scales(LIFT_REACH - side * (x - middle), 80, 32, 8)]
        else:
            values += [0.0] * 8
        ladder = ladder_at(x, y) if self.climbing else None
        if not ladder:
            return values + [0.0, 0.0]
        _, foot, top = ladder
        return values + [_part(y - LEDGES[top][0], 72), _part(LEDGES[foot][0] - y, 72)]

    def _lifts(self) -> list[float]:
        """Each column, with its two next lifts above Mario's feet and the one below. Then, for
        a Mario on the down lift, how far from the heights to jump at, here and a stride on."""
        values: list[float] = []
        for column in (UP_X, DOWN_X):
            gaps = sorted(at - self.y for at in lift_heights(self.state, column))
            above = [gap for gap in reversed(gaps) if gap <= 0]
            below = [gap for gap in gaps if gap > 0]
            values += _scales(column - self.x, 120, 24)
            for found, count in ((above, 2), (below, 1)):
                for gap in found[:count]:
                    values += [1.0, *_scales(gap, 110, 32, 8)]
                values += [0.0] * (4 * (count - len(found[:count])))
        for x in (self.x, self.x + 3):
            if self.riding and x in TO_B1:
                first, last = TO_B2.get(x, (0, 0))
                values += [_part(at - self.y, 16) for at in (TO_B1[x], first, last)]
            else:
                values += [0.0] * 3
        return values

    def _springs(self) -> list[float]:
        """The springs, last come first: where each is and will drop, and when it is nearest to
        Mario if he stays."""
        x, y, state = self.x, self.y, self.state
        self.paths = [
            [(at_x, at_y), *spring_path(at_x, at_y, arc)]
            for at_x, at_y, arc in springs(state).values()
        ]
        self.paths.sort(key=len, reverse=True)
        values = [_part(self.since_spring, 30), state["difficulty"] / 5]
        for path in self.paths[:SHOWN]:
            at_x, at_y = path[0]
            drop = next((t for t, (_, py) in enumerate(path) if py > SPRING_TOP), len(path) - 1)
            apart = [max(abs(px - x), abs(py - y)) for px, py in path]
            nearest = min(range(len(apart)), key=apart.__getitem__)
            values += [
                1.0,
                *_scales(at_x - x, 150, 24),
                *_scales(at_y - y, 150, 24),
                float(at_y > SPRING_TOP),
                *_scales(path[drop][0] - x, 100, 16),
                _part(drop, 150),
                *_scales(nearest, 150, 24),
                _part(apart[nearest], 32),
            ]
        return values + [0.0] * (12 * (SHOWN - len(self.paths[:SHOWN])))

    def _fireballs(self) -> list[float]:
        x, y = self.x, self.y
        slots = [thing for thing in _things(self.state, self.before, list(FIREBALLS))]
        values: list[float] = []
        for slot in range(len(FIREBALLS)):
            fire = next((thing for thing in slots if thing.slot == slot), None)
            if fire is None:
                values += [0.0] * 14
                continue
            away, below = fire.x - x, fire.y - y
            level = abs(below) <= 14
            values += [1.0, fire.x / 255, fire.y / 255]
            values += [*_scales(away, 120, 32, 12), *_scales(below, 120, 32)]
            values += [_part(fire.dx, 4), _part(fire.dy, 4), float(level)]
            values.append(float(level and away * fire.dx < 0))
            for sign in (-1, 1):
                values.append(float(abs(below) <= 20 and abs(away - sign * JUMP) <= 20))
        return values

    def _moves(self) -> list[float]:
        """Frames until a spring hits a Mario who keeps to each move."""
        values: list[float] = []
        for move in MOVES:
            way = _moved(self.x, self.y, move)
            hit = AHEAD
            for path in self.paths:
                for t, ((sx, sy), (mx, my)) in enumerate(zip(path[1 : hit + 1], way, strict=False)):
                    if abs(sx - mx) <= HIT_X and abs(sy - my) <= HIT_Y:
                        hit = t
                        break
            values += _scales(hit, AHEAD, 16)
        return values

    def _route(self) -> list[float]:
        """The frames left and the plain way's move, with and without a look at the fireballs."""
        plain = plain_walk(self.state, self.before, self.last)
        blind = next_move(self.state, self.before, mind_fire=False)
        left = frames_left(self.state)
        values = _scales(left, 1500, 300)
        return values + [float(move == name) for move in (plain, blind) for name in MOVES]

    def _crossing(self) -> list[float]:
        """On the way over the top ledge, what each move is worth and how far off the best."""
        found = self.crossing.worths(self.state, self.last)
        if not found:
            return [0.0] * 3 * len(CROSSING_MOVES)
        worths = list(found.values())
        best = max(worths)
        return worths + [min((best - worth) / far, 1) for far in FAR_OFF for worth in worths]
