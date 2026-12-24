"""Donkey Kong's conveyor screen as a map: floors, ladders, belts and pies, and the way up.

The game counts the screen as cleared once Mario stands on the top belt, so the way ends at the
top of either side ladder. Costs are frames. All numbers were measured on MAME 0.289; x and y
are Mario's RAM position.
"""

from __future__ import annotations

from killscreen.dkong_route import CLEARED, LOST, State, playing

CONVEYOR_SCREEN = 2

# name: (y standing, lowest x, highest x)
FLOORS = {
    "F0": (240, 21, 234),
    "F1": (200, 22, 233),
    "F2a": (160, 21, 67),
    "F2b": (160, 76, 171),
    "F2c": (160, 180, 234),
    "F3a": (120, 22, 112),
    "F3b": (120, 141, 233),
    "TOP": (80, 22, 233),
}
# Ends he falls or burns past.
OPEN = {("F2a", 1), ("F2b", -1), ("F2b", 1), ("F2c", -1), ("F3a", 1), ("F3b", -1)}
# x, floor at the foot, floor at the top. The last two sink and rise again.
LADDERS = (
    (43, "F0", "F1"),
    (99, "F0", "F1"),
    (155, "F0", "F1"),
    (211, "F0", "F1"),
    (83, "F1", "F2b"),
    (163, "F1", "F2b"),
    (43, "F2a", "F3a"),
    (99, "F2b", "F3a"),
    (155, "F2b", "F3b"),
    (211, "F2c", "F3b"),
    (35, "F3a", "TOP"),
    (219, "F3b", "TOP"),
)
SIDE_LADDERS = {35: 0, 219: 1}
# A ladder takes hold from 3 px left of its middle to 4 px right.
GRIP_LEFT, GRIP_RIGHT = 3, 4
# Where he jumps the gaps of the third floor: side, lowest and highest x, floor he lands on.
GAP_JUMPS = (("left", 78, 85, "F2a"), ("right", 162, 169, "F2c"))
JUMP = 21  # pixels a jump carries

WALK, CLIMB = 1.5, 2.45  # frames a pixel
BELT = 0.5  # pixels a frame
WITH_BELT, AGAINST_BELT = 1 / (1 / WALK + BELT), 1 / (1 / WALK - BELT)
JUMP_FRAMES = 46  # a jump and its landing
# The upper half of a side ladder: y of its end when up and down, and the frames of each phase.
# How long it stays down is up to the game's luck: 2 to 124 frames in 257 cases, 28 on average.
LADDER_UP, LADDER_DOWN = 104, 120
UP, SINKING, DOWN, RISING = 256, 122, 46, 68
LAST_CLIMB = 59  # frames from y 104 to the top belt
# A frame of waiting costs less than one of walking: where he has to wait either way, the
# shorter walk is the better.
WAITING = 0.8
FALLING = 1500.0  # frames left for a Mario with nothing under him

CLEARED_STEP = 0x16  # the game's step once Mario has reached the top

PIES = tuple(tuple(f"pie_{i}_{part}" for part in ("status", "x", "y")) for i in range(6))


def on_conveyors(state: State) -> bool:
    """Whether Mario can be moved on the conveyor screen."""
    return state["screen"] == CONVEYOR_SCREEN and playing(state)


def floor_at(x: float, y: float) -> str | None:
    """The floor Mario stands on."""
    for name, (at, low, high) in FLOORS.items():
        if at == y and low <= x <= high:
            return name
    return None


def ladder_at(x: float, y: float) -> tuple[int, str, str] | None:
    """The ladder a climbing Mario is on."""
    for ladder in LADDERS:
        at, foot, top = ladder
        if abs(at - x) <= 4 and FLOORS[top][0] - 2 <= y <= FLOORS[foot][0] + 2:
            return ladder
    return None


def lower_belt(state: State) -> int:
    """1 if the lower belt runs right, -1 if left."""
    return 1 if state["belt_way"] < 128 else -1


def belt(floor: str | None, lower: int) -> int:
    """The way a floor carries Mario. The middle belts turn while he is on the two lowest
    floors, but whenever he can be on them they run to the oil in the middle."""
    return {"F1": lower, "F3a": 1, "F3b": -1}.get(floor or "", 0)


# -- the way up ------------------------------------------------------------


def _outside(value: float, low: float, high: float) -> float:
    return max(low - value, value - high, 0)


def _ride(x: float, to: float, way: int) -> float:
    """Frames to walk to a place on a belt that runs `way`."""
    return abs(to - x) * (WITH_BELT if (to - x) * way > 0 else AGAINST_BELT)


class Way:
    """What the way up costs from the state it is made from. `now` is in frames after that
    state, as the lower belt turns and the side ladders sink and rise."""

    def __init__(self, state: State) -> None:
        self.lower = lower_belt(state)
        self.turn = 2 * state["belt_count"]
        self.ladders = [
            tuple(state[f"side_ladder_{i}_{part}"] for part in ("phase", "count", "y"))
            for i in range(2)
        ]

    def belt(self, now: float) -> int:
        """1 if the lower belt runs right, -1 if left."""
        return self.lower if now < self.turn else -self.lower

    def wait(self, slot: int, now: float) -> float:
        """Frames until a Mario who has reached the fixed half of a side ladder can go on."""
        phase, count, y = self.ladders[slot]
        if phase == 0:
            up, sinks = 0.0, 2.0 * count
        else:
            up = {
                1: (LADDER_DOWN - y) / 16 * SINKING + DOWN + RISING,
                2: DOWN + RISING,
                3: (y - LADDER_UP) / 16 * RISING,
            }[phase]
            sinks = up + UP
        while now + LAST_CLIMB > sinks:
            up = sinks + SINKING + DOWN + RISING
            sinks = up + UP
        return max(0.0, up - now)

    def floor_cost(self, floor: str, x: float, now: float) -> float:
        """Frames to the top from x on a floor."""
        if floor == "TOP":
            return 0.0
        return min(cost for _, _, _, cost in self.goals(floor, x, now))

    def goals(self, floor: str, x: float, now: float) -> list[tuple[float, float, str, float]]:
        """Where to go from a floor: the span to stand in, the move to make there and the
        frames to the top that way."""
        found = []
        if floor == "F2b":
            for side, low, high, to in GAP_JUMPS:
                land = min(max(x, low), high) + (JUMP if side == "right" else -JUMP)
                there = WALK * _outside(x, low, high) + JUMP_FRAMES
                cost = there + self.floor_cost(to, land, now + there)
                found.append((low, high, "jump_" + side, cost))
            return found
        way = belt(floor, self.belt(now))
        for ladder in LADDERS:
            at, foot, _ = ladder
            if foot == floor:
                there = _ride(x, at, way) if way else WALK * abs(x - at)
                cost = there + self.climb_cost(ladder, FLOORS[foot][0], now + there)
                found.append((at - GRIP_LEFT + 1, at + GRIP_RIGHT - 1, "up", cost))
        return found

    def climb_cost(self, ladder: tuple[int, str, str], y: float, now: float) -> float:
        at, _, top = ladder
        climb = CLIMB * (y - FLOORS[top][0])
        if top == "TOP":
            there = now + max(0.0, CLIMB * (y - LADDER_UP))
            return climb + WAITING * self.wait(SIDE_LADDERS[at], there)
        return climb + self.floor_cost(top, at, now + climb)


def frames_left(state: State) -> float:
    """Frames the way still takes from wherever Mario is."""
    x, y, way = state["mario_x"], state["mario_y"], Way(state)
    ladder = ladder_at(x, y) if state["mario_on_ladder"] else None
    if ladder:
        return way.climb_cost(ladder, y, 0)
    under = [
        (at, name) for name, (at, low, high) in FLOORS.items() if low <= x <= high and at >= y - 2
    ]
    return way.floor_cost(min(under)[1], x, 0) if under else FALLING


def way_on(state: State, second: bool) -> str:
    """Next move of the way up, by the best ladder or gap or the second best."""
    if state["mario_jumping"]:
        return "noop"
    if state["mario_on_ladder"]:
        return "up"
    x = state["mario_x"]
    floor = floor_at(x, state["mario_y"])
    ways = sorted(Way(state).goals(floor, x, 0), key=lambda way: way[3]) if floor else []
    if not ways:
        return "noop"
    low, high, do, _ = ways[min(int(second), len(ways) - 1)]
    return do if low <= x <= high else "right" if x < low else "left"


def conveyor_reward(before: State, state: State) -> tuple[float, bool]:
    """What a step from a state in play earned, and whether it ended the life or the screen."""
    if state["step"] == CLEARED_STEP or state["screen"] != before["screen"]:
        return CLEARED, True
    return (0.0, False) if on_conveyors(state) else (LOST, True)


EDGE_ROOM = 6  # pixels a step toward an open end needs


def guard(move: str, state: State, last: str) -> str:
    """The move, unless it walks off a floor. A jump button still held is let go first, as the
    game jumps when it goes down."""
    if state["mario_on_ladder"] or state["mario_jumping"]:
        return move
    x = state["mario_x"]
    if move in ("left", "right"):
        sign = 1 if move == "right" else -1
        floor = floor_at(x, state["mario_y"])
        if floor and (floor, sign) in OPEN:
            _, low, high = FLOORS[floor]
            if (high - x if sign > 0 else x - low) < EDGE_ROOM:
                return "noop"
    return "noop" if move.startswith("jump") and last.startswith("jump") else move
