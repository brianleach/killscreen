"""Q*bert's pyramid: 28 cubes, the hops between them, the discs and the colour rules.

Cubes are (row, column) as in games/qbert.toml: rows 1 to 7 from the top, and columns
counted from the right, so (2, 1) is down-right of the top cube. Cube numbers follow the
`cube_*` fields.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from itertools import pairwise

State = dict[str, int]
Cube = tuple[int, int]
Spot = tuple[float, float]

ROWS = 7
MOVES: dict[str, Cube] = {
    "up_right": (-1, -1),
    "down_right": (1, 0),
    "down_left": (1, 1),
    "up_left": (-1, 0),
}
CUBES: tuple[Cube, ...] = tuple((r, c) for r in range(1, ROWS + 1) for c in range(1, r + 1))
NUMBER: dict[Cube, int] = {cube: i for i, cube in enumerate(CUBES)}
COLORS = tuple(f"cube_{i}_color" for i in range(len(CUBES)))


DISCS = tuple(f"disc_{side}_{i}_pos" for side in ("right", "left") for i in range(ROWS))


def on_pyramid(cube: Cube) -> bool:
    return cube in NUMBER


def step_to(cube: Cube, move: str) -> Cube:
    """Where a hop goes, which may be off the edge."""
    down, left = MOVES[move]
    return cube[0] + down, cube[1] + left


# For each cube number, the cubes one hop away by move, without the hops off the edge.
HOPS: tuple[dict[str, int], ...] = tuple(
    {m: NUMBER[step_to(cube, m)] for m in MOVES if on_pyramid(step_to(cube, m))} for cube in CUBES
)


def _distances(start: int) -> tuple[int, ...]:
    found = {start: 0}
    queue = deque([start])
    while queue:
        at = queue.popleft()
        for to in HOPS[at].values():
            if to not in found:
                found[to] = found[at] + 1
                queue.append(to)
    return tuple(found[i] for i in range(len(CUBES)))


# Hops between two cubes: DISTANCE[a][b].
DISTANCE = tuple(_distances(i) for i in range(len(CUBES)))


def disc_field(cube: Cube, move: str) -> str | None:
    """The state field of the disc that this hop would land on, if one is there."""
    row, column = cube
    if move == "up_right" and column == 1:
        return f"disc_right_{row - 1}_pos"
    if move == "up_left" and column == row:
        return f"disc_left_{row - 1}_pos"
    return None


def discs(state: State) -> list[tuple[int, str]]:
    """(cube number, move) of every hop that ends on a disc."""
    found = []
    for row in range(1, ROWS + 1):
        for cube, move in (((row, 1), "up_right"), ((row, row), "up_left")):
            field = disc_field(cube, move)
            assert field is not None
            if state[field]:
                found.append((NUMBER[cube], move))
    return found


# What a landing makes of a cube, as the colour's part in the round: 0 the start colour,
# 1 the one between, 2 the target. Measured with six hops on one cube in every round up to
# level 9 round 4. Levels 1 and 3 have no colour between.
START, BETWEEN, TARGET = 0, 1, 2
AFTER_LANDING = (
    (TARGET, TARGET, TARGET),
    (BETWEEN, TARGET, TARGET),
    (TARGET, TARGET, START),
    (BETWEEN, TARGET, BETWEEN),
    (BETWEEN, TARGET, START),
)


def rule(state: State) -> tuple[int, int, int]:
    """AFTER_LANDING for the round being played; levels 5 to 9 share the last one."""
    return AFTER_LANDING[min(state["level"] // 4, len(AFTER_LANDING) - 1)]


def landings_needed(after: tuple[int, int, int]) -> tuple[int, int, int]:
    """Landings that finish a cube, by the part its colour plays."""
    return (1 if after[START] == TARGET else 2), 1, 0


def parts(state: State) -> tuple[int, ...]:
    """The part each cube's colour plays in the round."""
    # The between colour goes first: a round that does not use it may repeat another there.
    part = {state["color_other"]: BETWEEN, state["color_start"]: START}
    part[state["color_target"]] = TARGET
    return tuple(part[state[key]] for key in COLORS)


def cube_at(state: State) -> Cube:
    """The cube Q*bert is on or hopping to; off the pyramid when he hops off an edge."""
    return state["qbert_row"], state["qbert_col"]


def spot(cube: Cube) -> Spot:
    """Where a sprite standing on a cube is, in the game's pixels: y grows upward."""
    row, column = cube
    return 125 + 16 * (row - 1) - 32 * (column - 1), 203 - 23.7 * (row - 1)


# Frames of Q*bert's hop in the air.
AIR = 25
# Height gained by each frame of a hop, up and down the pyramid.
RISE = (0, 4, 6, 9, 12, 14, 17, 19, 20, 22, 24, 25, 26, 27, 28, 28, 29, 29, 29, 29, 29, 28, 27)
RISE += (27, 25, 24)
DROP = (0, 1, 2, 3, 4, 4, 5, 5, 5, 5, 4, 4, 3, 2, 1, 0, -2, -4, -6, -8, -10, -12, -15, -18, -21)
DROP += (-24,)


def in_air(start: Cube, end: Cube, frame: int, air: int = AIR) -> Spot:
    """Where a sprite is `frame` frames into a hop that takes `air`."""
    if frame >= air or start == end:
        return spot(end)
    x, y = spot(start)
    side = 16 if (end[0] > start[0]) == (end[1] == start[1]) else -16
    height = DROP if end[0] > start[0] else RISE
    return x + side * frame / air, y + height[max(frame, 0) * AIR // air]


# Enemy kinds as in games/qbert.toml.
GREEN_BALL, RED_BALL, SLICK_OR_SAM, COILY = (0, 1), (16, 17), (32, 33), (48, 49)
FROM_LEFT, FROM_RIGHT = 18, 19
SLOTS = tuple(
    tuple(f"enemy_{i}_{f}" for f in ("active", "kind", "x", "y", "timer", "row", "col"))
    for i in range(10)
)


def cause_of_death(state: State) -> str:
    """What killed Q*bert, from a state in the pause after his death."""
    if not on_pyramid(cube_at(state)):
        return "fell"
    found = [
        (abs(state[x] - state["qbert_x"]) + abs(state[y] - state["qbert_y"]), state[kind])
        for active, kind, x, y, *_ in SLOTS
        if state[active] and state[kind] not in (*GREEN_BALL, *SLICK_OR_SAM)
    ]
    if not found:
        return "unknown"
    kind = min(found)[1]
    if kind in COILY:
        return "coily"
    return "red ball" if kind in RED_BALL else "side walker"


def lives_lost_to(states: Sequence[State]) -> list[str]:
    """What took each life lost along these states, as the pause after a death shows it."""
    return [cause_of_death(a) for a, b in pairwise(states) if b["lives"] < a["lives"]]


def coily_hop(coily: Cube, prey: Cube) -> Cube:
    """Where Coily hops next. `prey` is the cube Q*bert last landed on, not the one he is
    hopping to: Coily goes up when it is no lower than he is, and always to its side."""
    if prey[0] > coily[0]:
        return coily[0] + 1, coily[1] + (prey[1] > coily[1])
    return coily[0] - 1, coily[1] - (prey[1] < coily[1])
