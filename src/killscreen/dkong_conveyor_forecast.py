"""What each of a few plans of Mario's leads to on Donkey Kong's conveyor screen, over the next 120
frames: the odds that a fireball or a pie gets him, and how far up he is then.

The fireballs keep the rules of the rivet screen (see dkong_rivet_forecast), at a speed that
hangs on the difficulty. Their next turn, and when they pick one, is in memory before it shows:
here they go by how they moved, and may pick a new way at any time. Pies ride the belts.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

from killscreen.dkong_conveyor_route import (
    BELT,
    CLIMB,
    FALLING,
    FLOORS,
    GRIP_LEFT,
    GRIP_RIGHT,
    LADDERS,
    OPEN,
    PIES,
    SIDE_LADDERS,
    WALK,
    Way,
    belt,
    floor_at,
    guard,
    ladder_at,
    lower_belt,
)
from killscreen.dkong_rivet_forecast import DOWN, JUMP_RISE, LEFT, LEFT_SLOW, RIGHT, UP
from killscreen.dkong_rivet_route import FIREBALLS
from killscreen.dkong_route import State

STEP = 4  # frames
STEPS = 30
HORIZON = STEP * STEPS
TIMES = np.arange(2, HORIZON + 1, 2)
SOON = 48

# -- fireballs -------------------------------------------------------------

# Where they turn back: y, lowest and highest x of each floor.
FIRE_FLOORS = {
    "F0": (240, 16, 239),
    "F1": (200, 16, 239),
    "F2a": (160, 24, 63),
    "F2b": (160, 80, 167),
    "F2c": (160, 184, 231),
    "F3a": (120, 15, 119),
    "F3b": (120, 136, 240),
    "TOP": (80, 16, 239),
}
PICK_EVERY = 43  # over the speed: frames between picks of way 0 or 1
PICK_PHASES = (1 / 6, 1 / 2, 5 / 6)
TAKES_LADDER = 0.25
# How near one kills: sideways, above Mario and below him. The game adds the sizes in each
# record (+9 and +$0A) to Mario's.
FIRE_REACH = (7, 7, 9)
PIE_REACH = (12, 8, 8)


def fire_speed(difficulty: int) -> float:
    """Pixels a frame on ways 1 and 2. Way 0 goes half as fast, and up a ladder a third."""
    return 0.5 if difficulty <= 2 else 0.75 if difficulty <= 4 else 0.875


class Fire(NamedTuple):
    x: int
    y: int
    ways: tuple[tuple[int, float], ...]  # ways it may be going, with their odds


class FireWatch:
    """Tells which way each fireball goes from how it moved. Call `observe` once per step."""

    def __init__(self) -> None:
        self.seen: dict[int, list[tuple[int, int]]] = {}

    def observe(self, state: State) -> list[Fire]:
        speed, fires = fire_speed(state["difficulty"]), []
        for slot, (status, fire_x, fire_y) in enumerate(FIREBALLS):
            x, y = state[fire_x], state[fire_y]
            if not state[status] or not x:
                self.seen.pop(slot, None)
                continue
            track = self.seen.get(slot, [])
            if track and max(abs(x - track[-1][0]), abs(y - track[-1][1])) > 12:
                track = []  # another fireball in the same slot
            self.seen[slot] = track = [*track[-6:], (x, y)]
            fires.append(Fire(x, y, _ways(track, speed)))
        return fires


UNKNOWN = ((LEFT_SLOW, 0.4), (RIGHT, 0.4), (LEFT, 0.2))


def _ways(track: list[tuple[int, int]], speed: float) -> tuple[tuple[int, float], ...]:
    x, y = track[-1]
    off_floor = min(abs(y - at) for at, _, _ in FIRE_FLOORS.values())
    if len(track) == 1:
        return UNKNOWN
    dx, dy = x - track[-2][0], y - track[-2][1]
    if dx == 0 and (off_floor > 4 or len(track) > 2 and track[-3][0] == x):
        return ((DOWN, 1.0),) if dy > 1 or (off_floor <= 4 and dy > 0) else ((UP, 1.0),)
    if dx >= 0:
        return ((RIGHT, 1.0),)
    # Left it goes at two speeds: tell them by the pixels since it last turned.
    steps = 1
    while steps < len(track) - 1 and track[-1 - steps][0] < track[-2 - steps][0]:
        steps += 1
    pace = (track[-1 - steps][0] - x) / (STEP * steps * speed)
    if steps == 1:
        return ((LEFT_SLOW, 0.5), (LEFT, 0.5))
    return ((LEFT_SLOW, 1.0),) if pace < 0.78 else ((LEFT, 1.0),)


Point = tuple[float, float, float]  # frame, x, y


def _fire_floor(x: float, y: float) -> str:
    return min(
        FIRE_FLOORS,
        key=lambda n: (
            abs(FIRE_FLOORS[n][0] - y) + max(FIRE_FLOORS[n][1] - x, x - FIRE_FLOORS[n][2], 0)
        ),
    )


def _ladder_of(x: float, y: float) -> tuple[int, str, str] | None:
    for at, foot, top in LADDERS:
        if abs(at - x) <= 4 and FIRE_FLOORS[top][0] - 4 <= y <= FIRE_FLOORS[foot][0] + 4:
            return at, foot, top
    return None


@lru_cache(maxsize=200_000)
def fire_paths(
    x: int, y: int, way: int, speed: float, mario_y: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every way a fireball can go: odds, then x and y at each of TIMES. `mario_y` is the floor
    he is on or over, as they come down only to a Mario who is lower."""
    found: list[tuple[float, list[Point]]] = []
    pace = {LEFT_SLOW: -speed / 2, RIGHT: speed, LEFT: -speed}

    def walk(odds: float, points: list[Point], floor: str, way: int, pick: float) -> None:
        now, x, _ = points[-1]
        height, low, high = FIRE_FLOORS[floor]
        rate = pace[way]
        turn = now + max(0.0, (high - x if rate > 0 else x - low) / abs(rate))
        until = min(turn, pick, HORIZON)
        if way != LEFT_SLOW:
            ladders = [(at, top, UP) for at, foot, top in LADDERS if foot == floor]
            if mario_y > height + 3:
                ladders += [
                    (at, foot, DOWN)
                    for at, foot, top in LADDERS
                    if top == floor and at not in SIDE_LADDERS
                ]
            ahead = [((at - x) / rate, at, to, way_on) for at, to, way_on in ladders]
            ahead = [entry for entry in ahead if entry[0] > 0]
            if ahead and now + min(ahead)[0] < until:
                away, at, _, _ = min(ahead)
                here = [*points, (now + away, at, height)]
                taken = [(to, on) for away_too, _, to, on in ahead if away_too == away]
                for to, on in taken:
                    climb(odds * TAKES_LADDER / len(taken), here, to, on, pick)
                beyond = (now + away + 0.1, at + 0.1 * rate, height)
                walk(odds * (1 - TAKES_LADDER), [*here, beyond], floor, way, pick)
                return
        points = [*points, (until, x + rate * (until - now), height)]
        if until >= HORIZON or odds < 0.004:
            found.append((odds, points))
        elif until == pick:
            for picked in (LEFT_SLOW, RIGHT):
                walk(odds / 2, points, floor, picked, pick + PICK_EVERY / speed)
        else:
            walk(odds, points, floor, LEFT if way == RIGHT else RIGHT, pick)

    def climb(odds: float, points: list[Point], to: str, way: int, pick: float) -> None:
        now, x, y = points[-1]
        end = FIRE_FLOORS[to][0]
        there = now + abs(end - y) / (speed / 3 if way == UP else speed)
        points = [*points, (there, x, end)]
        if there >= HORIZON:
            found.append((odds, points))
        else:
            walk(odds, points, to, LEFT_SLOW, max(pick, there + 1))

    start = [(0.0, float(x), float(y))]
    ladder = _ladder_of(x, y) if way in (UP, DOWN) else None
    for phase in PICK_PHASES:
        pick = phase * PICK_EVERY / speed
        if ladder:
            climb(1.0, start, ladder[2] if way == UP else ladder[1], way, pick)
        else:
            walk(1.0, start, _fire_floor(x, y), way if way in pace else LEFT_SLOW, pick)
    places = [_at_times(points) for _, points in found]
    return (
        np.array([odds for odds, _ in found]) / len(PICK_PHASES),
        np.array([xs for xs, _ in places]),
        np.array([ys for _, ys in places]),
    )


def _at_times(points: list[Point]) -> tuple[np.ndarray, np.ndarray]:
    frames, xs, ys = zip(*points, strict=True)
    return np.interp(TIMES, frames, xs), np.interp(TIMES, frames, ys)


# -- pies ------------------------------------------------------------------


def pies(state: State) -> list[tuple[int, int]]:
    """Where each pie on the screen is. RAM holds a new one for up to 6 frames before it shows."""
    return [(state[x], state[y]) for on, x, y in PIES if state[on] and 9 <= state[x] <= 245]


def _belt_travel(state: State) -> np.ndarray:
    """Pixels the lower belt will have moved at each of TIMES."""
    turn = 2 * state["belt_count"]
    return lower_belt(state) * BELT * np.where(TIMES <= turn, TIMES, 2 * turn - TIMES)


def pie_paths(state: State) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for x, y in pies(state):
        # On the middle belts they end in the oil.
        travel = _belt_travel(state) if y > 160 else BELT * TIMES * (1 if x < 128 else -1)
        path = x + travel
        gone = (path < 5) | (path > 250) if y > 160 else (np.abs(path - 128) < 1).cumsum() > 0
        xs.append(np.where(gone, -999.0, path))
        ys.append(np.full(len(TIMES), float(y)))
    shape = (len(xs), len(TIMES))
    return np.array(xs).reshape(shape), np.array(ys).reshape(shape)


# -- Mario -----------------------------------------------------------------

WAY = "way"
# Moves to make first, before the way up. The last goes for the second-best ladder or gap.
PLANS: dict[str, tuple[str, ...]] = {
    "way": (),
    "wait_2": ("noop",) * 2,
    "wait_5": ("noop",) * 5,
    "wait_10": ("noop",) * 10,
    "wait_20": ("noop",) * 20,
    "left_3": ("left",) * 3,
    "left_8": ("left",) * 8,
    "right_3": ("right",) * 3,
    "right_8": ("right",) * 8,
    "jump": ("jump",),
    "jump_left": ("jump_left",),
    "jump_right": ("jump_right",),
    "way_3_jump": (WAY,) * 3 + ("jump_on",),
    "way_6_jump": (WAY,) * 6 + ("jump_on",),
    "down_4": ("down",) * 4,
    "down_12": ("down",) * 12,
    "other": (),
}
PLAN_NAMES = tuple(PLANS)
JUMP_LENGTH, LANDING = 42, 4


class Walker:
    """Mario as he moves by a plan, four frames at a time."""

    def __init__(self, state: State, second: bool) -> None:
        self.second = second
        self.state, self.costs = state, Way(state)
        self.frame = 0
        self.x, self.y = float(state["mario_x"]), float(state["mario_y"])
        self.lost = self.done = False
        self.ladder = ladder_at(self.x, self.y) if state["mario_on_ladder"] else None
        self.air: int | None = None
        self.side, self.stiff = 0, 0
        self.goal: tuple[str, float, float, str] | None = None
        if state["mario_jumping"] and state["mario_jump_frames"] < JUMP_LENGTH:
            self.air = state["mario_jump_frames"]
            speed = state["mario_jump_dx"]
            self.side = 0 if not speed else -1 if speed >= 0x8000 else 1
            self.ground = self.y + JUMP_RISE[self.air]
        self.floor = None if self.ladder or self.air is not None else self._nearest_floor()

    def _nearest_floor(self) -> str | None:
        for name, (at, low, high) in FLOORS.items():
            if abs(at - self.y) <= 4 and low - 1 <= self.x <= high + 1:
                self.y = float(at)
                return name
        return None

    def way(self) -> str:
        """The next move of the way up."""
        if self.ladder:
            return "up"
        if self.floor is None:
            return "noop"
        if self.goal is None or self.goal[0] != self.floor:
            ways = sorted(self.costs.goals(self.floor, self.x, self.frame), key=lambda way: way[3])
            pick = ways[min(int(self.second), len(ways) - 1)] if ways else (0, 255, "noop", 0)
            self.goal = (self.floor, *pick[:3])
        _, low, high, do = self.goal
        if low <= self.x <= high:
            return do
        return "right" if self.x < low else "left"

    def _side_limit(self) -> float:
        """How high the side ladder he is on lets him climb by now."""
        slot = SIDE_LADDERS.get(self.ladder[0])
        if slot is None:
            return 0.0
        phase = self.state[f"side_ladder_{slot}_phase"]
        if phase == 0:
            up = self.frame < 2 * self.state[f"side_ladder_{slot}_count"]
        else:
            rises = (self.state[f"side_ladder_{slot}_y"] - 104) * 68 / 16
            up = phase == 3 and self.frame >= rises
        return 0.0 if up else 104.0

    def step(self, move: str) -> None:
        self.frame += STEP
        if self.lost or self.done:
            return
        if self.air is not None:
            self._fly(STEP)
            return
        if self.stiff:
            self.stiff = max(0, self.stiff - STEP)
            move = "noop"
        if self.ladder:
            self._climb(move)
            return
        if move == "up":
            for ladder in LADDERS:
                if ladder[1] == self.floor and -GRIP_LEFT <= self.x - ladder[0] <= GRIP_RIGHT:
                    self.ladder, self.x, self.floor = ladder, float(ladder[0]), None
                    self._climb(move)
                    return
        if move.startswith("jump"):
            self.side = {"jump_left": -1, "jump_right": 1}.get(move, 0)
            self.air, self.ground, self.floor = 0, self.y, None
            self._fly(STEP)
            return
        speed = {"left": -1, "right": 1}.get(move, 0) / WALK
        self._drift(STEP * (speed + BELT * belt(self.floor, self.costs.belt(self.frame))))

    def _drift(self, by: float) -> None:
        if self.floor is None:
            self.lost = True
            return
        _, low, high = FLOORS[self.floor]
        self.x += by
        for sign, past in ((-1, self.x < low), (1, self.x > high)):
            if past and (self.floor, sign) in OPEN:
                self.lost = True
        self.x = min(max(self.x, low), high)

    def _climb(self, move: str) -> None:
        _, foot, top = self.ladder
        if move == "up":
            self.y = min(self.y, max(self.y - STEP / CLIMB, self._side_limit()))
        elif move == "down":
            self.y += STEP / 2
        if self.y <= FLOORS[top][0]:
            self.y, self.floor, self.ladder = float(FLOORS[top][0]), top, None
            self.done = top == "TOP"
        elif self.y >= FLOORS[foot][0]:
            self.y, self.floor, self.ladder = float(FLOORS[foot][0]), foot, None

    def _fly(self, frames: int) -> None:
        left = min(frames, JUMP_LENGTH - self.air)
        self.x += self.side * left / 2
        self.x = min(max(self.x, 21.0), 234.0)
        self.air += left
        if self.air < JUMP_LENGTH:
            self.y = self.ground - float(JUMP_RISE[self.air])
            return
        self.y, self.air = self.ground, None
        self.floor = self._nearest_floor()
        self.lost, self.stiff = self.floor is None, LANDING

    def cost(self) -> float:
        if self.done:
            return 0.0
        if self.ladder:
            return self.costs.climb_cost(self.ladder, self.y, self.frame)
        floor = self.floor or floor_at(round(self.x), round(getattr(self, "ground", self.y)))
        return self.costs.floor_cost(floor, self.x, self.frame) if floor else FALLING


def follow(state: State, plan: str) -> tuple[np.ndarray, np.ndarray, Walker, str]:
    """Mario's x and y at each of TIMES by a plan, where he ends, and his first move."""
    mario = Walker(state, plan == "other")
    first, xs, ys = "", [mario.x], [mario.y]
    moves = PLANS[plan]
    for i in range(STEPS):
        move = moves[i] if i < len(moves) else WAY
        if move == WAY:
            move = mario.way()
        elif move == "jump_on":
            on = mario.way()
            move = on if on.startswith("jump") else {"left": "jump_left"}.get(on, "jump_right")
        if not first:
            first = move
        mario.step(move)
        xs += [mario.x if not mario.done else -500.0]
        ys += [mario.y]
    frames = STEP * np.arange(STEPS + 1)
    return np.interp(TIMES, frames, xs), np.interp(TIMES, frames, ys), mario, first


class Forecast(NamedTuple):
    soon: np.ndarray  # (PLANS,) odds that something gets him within SOON frames
    late: np.ndarray  # within HORIZON
    first: np.ndarray  # the first frame that something could, HORIZON if nothing can
    cost: np.ndarray  # frames left to the top at the end
    moves: list[str]  # each plan's first move


LAGS = ((0, 0.7), (2, 0.3))  # a move may come a step late, in TIMES, with its odds


def forecast(state: State, fires: list[Fire]) -> Forecast:
    followed = [follow(state, plan) for plan in PLAN_NAMES]
    x = np.array([f[0] for f in followed])
    y = np.array([f[1] for f in followed])
    count = len(PLAN_NAMES)
    soon, late = np.zeros(count), np.zeros(count)
    first = np.full(count, float(HORIZON))
    under = [at for at, _, _ in FLOORS.values() if at >= state["mario_y"] - 2]
    speed, mario_y = fire_speed(state["difficulty"]), min(under, default=240)
    threats = [
        (odds, fire_paths(fire.x, fire.y, way, speed, mario_y))
        for fire in fires
        for way, odds in fire.ways
    ]
    pie_x, pie_y = pie_paths(state)
    for lag, share in LAGS:
        if lag:
            late_x = np.concatenate([np.repeat(x[:, :1], lag, 1), x[:, :-lag]], axis=1)
            late_y = np.concatenate([np.repeat(y[:, :1], lag, 1), y[:, :-lag]], axis=1)
        else:
            late_x, late_y = x, y
        escape_soon, escape_late = np.ones(count), np.ones(count)
        for odds, (path_odds, fire_x, fire_y) in threats:
            when = _meets(late_x, late_y, fire_x, fire_y, FIRE_REACH)
            escape_soon *= 1 - odds * ((when <= SOON) * path_odds).sum(axis=1)
            escape_late *= 1 - odds * ((when <= HORIZON) * path_odds).sum(axis=1)
            first = np.minimum(first, when.min(axis=1))
        if len(pie_x):
            when = _meets(late_x, late_y, pie_x, pie_y, PIE_REACH).min(axis=1)
            escape_soon *= when > SOON
            escape_late *= when > HORIZON
            first = np.minimum(first, when)
        soon += share * (1 - escape_soon)
        late += share * (1 - escape_late)
    lost = np.array([f[2].lost for f in followed])
    late[lost] = 1.0
    cost = np.array([f[2].cost() for f in followed])
    return Forecast(soon, late, first, cost, [f[3] for f in followed])


def _meets(
    x: np.ndarray, y: np.ndarray, to_x: np.ndarray, to_y: np.ndarray, reach: tuple[int, int, int]
) -> np.ndarray:
    """The first frame that each plan meets each path, twice HORIZON if it never does."""
    side, above, below = reach
    down = to_y[None] - y[:, None]
    hit = (np.abs(to_x[None] - x[:, None]) <= side) & (down >= -above) & (down <= below)
    return np.where(hit.any(axis=2), TIMES[hit.argmax(axis=2)], 2 * HORIZON)


# What a lost life is reckoned at, in frames. One that is seen late can still be dodged.
SOON_PRICE, LATE_PRICE = 900.0, 500.0


def worth(ahead: Forecast) -> np.ndarray:
    return -SOON_PRICE * ahead.soon - LATE_PRICE * ahead.late - ahead.cost


STAY = 15.0  # how much better another plan must be than the way up


def rule_move(state: State, ahead: Forecast, last: str) -> str:
    """The first move of the plan that comes out best."""
    if state["mario_jumping"]:
        return "noop"
    value = worth(ahead)
    value[0] += STAY
    return guard(ahead.moves[int(value.argmax())], state, last)


class Rules:
    """Plays by the forecast alone, with no search and no net. Call `choose` once per step while
    Mario can be moved, and `forget` when a life ends."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.watch = FireWatch()

    def choose(self, state: State, last: str) -> str:
        return rule_move(state, forecast(state, self.watch.observe(state)), last)
