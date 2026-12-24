"""How likely Q*bert is to live through each move he can make now, by what a player can see
and the clocks of the enemies, which he cannot.

A ball falls to either side at each landing and a side walker goes up or across; which one is
not in the state a player sees, so both count as even chances. Coily's hops follow a rule. All
times and paths were read from the game frame by frame: rounds 1 to 36 for the balls, 1 to 13
for Coily, 3 to 13 for the side walkers.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from killscreen.qbert_route import (
    AIR,
    COILY,
    CUBES,
    DISTANCE,
    FROM_LEFT,
    FROM_RIGHT,
    HOPS,
    MOVES,
    NUMBER,
    RED_BALL,
    ROWS,
    SLOTS,
    Cube,
    State,
    coily_hop,
    cube_at,
    discs,
    in_air,
    on_pyramid,
    spot,
)

# Frames, counted from now. A hop takes 9 steps of 4 frames and he is back on a cube, ready.
HOP_FRAMES, WAIT_FRAMES, HORIZON = 36, 4, 108
# How often the game is given his last input again instead. After any step that is no input at
# all, so a hop starts a wait late, or later still.
STICKS = 0.25
# His hop begins this long after the stick is read.
REACTS = 2
# How often a path is looked at.
EVERY = 2
SAMPLES = np.arange(0, HORIZON + HOP_FRAMES + 1, EVERY)
MOVE_SAMPLES = HOP_FRAMES // EVERY + 1
# They touch within about 3 pixels each way. The rest allows for a frame or two of error.
TOUCH_X, TOUCH_Y = 4, 7
WALKER_TOUCH = 7, 7
# Two hops look alike at their start. Both count when they fit the place this nearly as well.
ALIKE = 3
# Where a ball stands, against where Q*bert stands on the same cube.
BALL_X, BALL_Y = -1.5, -0.7
# Frames in the air by round, for the slow and the fast one of each pair of kinds. The last
# number stands for all later rounds.
SLOW = (30, 44, 30, 30, 30, 30, 30, 26, 30, 30, 26, 23, 30, 30, 26, 23, 23, 26, 23)
FAST = (26, 26, 23, 23, 26, 23, 21, 21, 23, 21, 21, 21, 21, 21, 17, 17, 21, 17)
BALL_STANDS, COILY_STANDS = 13, 17
# A new ball drops from here onto row 2, taking this much longer than its hops do.
TOP, DROPS_LONGER = 241, 2
# The chance that a new arrival is a harmful ball, and that it comes down on one of the two cubes.
ARRIVES = 0.35
WALKER_AIR = 40
ACROSS_X = (0, -1, -1, -1, -2, -2, -2, -2, -2, -2, -2, -2, -2, -1, -1, 0, 0, 1, 2, 2, 3, 4, 5, 6, 7)
ACROSS_X += (8, 10, 11, 12, 14, 15, 17, 19, 20, 22, 24, 26, 28, 30, 32, 32)
ACROSS_Y = (0, -1, -2, -2, -3, -3, -4, -4, -5, -5, -5, -6, -6, -6, -7, -7, -7, -7, -7, -7, -7, -7)
ACROSS_Y += (-7, -7, -7, -6, -6, -6, -6, -5, -5, -5, -4, -4, -3, -3, -2, -2, -1, 0, 0)
UP_X = (0, -1, -2, -3, -3, -4, -5, -5, -5, -6, -6, -6, -6, -7, -6, -6, -6, -6, -6, -5, -5, -4, -4)
UP_X += (-3, -3, -2, -1, 0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 13, 15, 17, 17)
UP_Y = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9, 10, 11, 12)
UP_Y += (13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 24)
WALKS = (np.array([ACROSS_X, ACROSS_Y]).T, np.array([UP_X, UP_Y]).T)
# Where the walkers come on, which way they go, and how far apart the places they stand on are.
WALKERS = {FROM_LEFT: (15, 1), FROM_RIGHT: (237, -1)}
FLOOR, STEP_ACROSS, STEP_UP = 34, 32.5, (16.5, 24.5)
Path = np.ndarray


@lru_cache(maxsize=1024)
def _hop(start: Cube, end: Cube, air: int) -> Path:
    """A hop frame by frame, under 1 KB each."""
    return np.array([in_air(start, end, n, air) for n in range(air + 1)])


def _in_air(start: Cube, end: Cube, frames: np.ndarray, air: int) -> Path:
    return _hop(start, end, air)[np.minimum(frames, air)]


def air_frames(level: int, kind: int) -> int:
    times = FAST if kind % 2 else SLOW
    return times[min(level, len(times) - 1)]


def _ball(cube: Cube, lands: int, air: int, way: Path, chance: float) -> list[tuple[float, Path]]:
    """Every way a ball may go on from `cube`, where it lands at frame `lands`. `way` holds its
    places up to then."""
    way = way.copy()
    if cube[0] > ROWS:  # it has hopped off the bottom row, and goes on down
        way[SAMPLES >= lands] = -1000
        return [(chance, way)]
    way[SAMPLES >= lands] = spot(cube)
    leaves = lands + BALL_STANDS
    if leaves > SAMPLES[-1]:
        return [(chance, way)]
    flying = SAMPLES >= leaves
    found = []
    for side in (0, 1):
        to = (cube[0] + 1, cube[1] + side)
        on = way.copy()
        on[flying] = _in_air(cube, to, SAMPLES[flying] - leaves, air)
        found += _ball(to, leaves + air, air, on, chance / 2)
    return found


def _falling(cube: Cube, lands: int, air: int, chance: float) -> list[tuple[float, Path]]:
    """A new ball that comes down on `cube` at frame `lands`."""
    x, y = spot(cube)
    drop = air + DROPS_LONGER
    done = np.clip((SAMPLES - (lands - drop)) / drop, 0, 1)
    way = np.stack([np.full(len(SAMPLES), x), TOP - (TOP - y) * done**2], axis=1)
    way[lands - drop > SAMPLES] = -1000
    return _ball(cube, lands, air, way, chance)


def _ball_paths(state: State, slot: tuple[str, ...]) -> list[tuple[float, Path]]:
    _, kind, x_key, y_key, timer, row, col = slot
    cube, x, y = (state[row], state[col]), state[x_key], state[y_key]
    air = air_frames(state["level"], state[kind])
    way = np.zeros((len(SAMPLES), 2))
    if state[timer] >= 16:
        # As if it had landed when its timer was at the top.
        return _ball(cube, state[timer] - 16 - BALL_STANDS, air, way, 1.0)
    to_x, to_y = spot(cube)
    x, y = x - BALL_X, y - BALL_Y
    if cube[0] == 2 and abs(x - to_x) <= 2 and y > to_y:
        drop = air + DROPS_LONGER
        done = min(1.0, max(0, TOP - y) / (TOP - to_y)) ** 0.5
        return _falling(cube, round(drop * (1 - done)), air, 1.0)
    before = (cube[0] - 1, cube[1] - (x > to_x))
    off = np.abs(_in_air(before, cube, np.arange(air + 1), air) - (x, y)).sum(1)
    left = air - int(off.argmin())
    flying = SAMPLES < left
    way[flying] = _in_air(before, cube, SAMPLES[flying] + air - left, air)
    return _ball(cube, left, air, way, 1.0)


def _walk(
    at: tuple[float, float], leaves: int, side: int, way: Path, chance: float
) -> list[tuple[float, Path]]:
    """Every way a walker may go on from a place it leaves at frame `leaves`."""
    if leaves > SAMPLES[-1]:
        return [(chance, way)]
    found = []
    flying = SAMPLES >= leaves
    for steps in WALKS:
        on = way.copy()
        on[flying] = at + steps[np.minimum(SAMPLES[flying] - leaves, WALKER_AIR)] * (side, 1)
        end = (at[0] + side * steps[-1][0], at[1] + steps[-1][1])
        found += _walk(end, leaves + WALKER_AIR + BALL_STANDS, side, on, chance / 2)
    return found


def _walker_paths(state: State, slot: tuple[str, ...]) -> list[tuple[float, Path]]:
    _, kind, x_key, y_key, timer, *_ = slot
    here = np.array([state[x_key], state[y_key]], dtype=float)
    begin, side = WALKERS[state[kind]]
    way = np.tile(here, (len(SAMPLES), 1))
    if state[timer] >= 16:
        return _walk(tuple(here), state[timer] - 15, side, way, 1.0)
    if here[1] < FLOOR and side * (here[0] - begin) < 0:  # it is still coming on
        return _walk((begin, FLOOR), BALL_STANDS + 6, side, way, 1.0)
    # In the air: the hop and the frame of it that began on a place where it can stand.
    fits = []
    for steps in WALKS:
        from_x = side * (here[0] - begin) - steps[:, 0]
        from_y = here[1] - FLOOR - steps[:, 1]
        up = np.round(from_y / STEP_UP[1])
        across = np.round((from_x - up * STEP_UP[0]) / STEP_ACROSS)
        off = abs(from_y - up * STEP_UP[1])
        off += abs(from_x - up * STEP_UP[0] - across * STEP_ACROSS)
        off[(up < 0) | (across < 0)] = np.inf
        fits.append(off)
    best = [off.min() for off in fits]
    hops = [i for i in range(len(WALKS)) if best[i] <= min(best) + ALIKE]
    found = []
    for steps, frame in ((WALKS[i], int(fits[i].argmin())) for i in hops):
        way = here + (steps[np.minimum(SAMPLES + frame, WALKER_AIR)] - steps[frame]) * (side, 1)
        lands = WALKER_AIR - frame
        found += _walk(tuple(way[-1]), lands + BALL_STANDS, side, way, 1 / len(hops))
    return found


Touch = tuple[int, int]


def enemy_paths(state: State) -> list[tuple[Touch, list[tuple[float, Path]]]]:
    """For each harmful enemy but the hatched Coily: how near is a touch, and (chance, places at
    SAMPLES) of all its ways."""
    ball, found = (TOUCH_X, TOUCH_Y), []
    for i, slot in enumerate(SLOTS):
        active, kind = state[slot[0]], state[slot[1]]
        if not active or (i == 0 and snake_now(state)):
            continue
        if kind in (*RED_BALL, *COILY):
            paths = _ball_paths(state, slot)
            found.append((ball, [(chance, way + (BALL_X, BALL_Y)) for chance, way in paths]))
        elif kind in WALKERS:
            found.append((WALKER_TOUCH, _walker_paths(state, slot)))
    if state["frozen"]:
        still = min(state["freeze_timer"], int(SAMPLES[-1])) // EVERY
        index = np.maximum(np.arange(len(SAMPLES)) - still, 0)
        return [(near, [(chance, way[index]) for chance, way in ways]) for near, ways in found]
    air = air_frames(state["level"], 1)
    lands = state["spawn_timer"] + air + DROPS_LONGER
    if lands <= SAMPLES[-1]:
        new = [w for cube in ((2, 1), (2, 2)) for w in _falling(cube, lands, air, ARRIVES)]
        found.append((ball, new))
    return found


# Coily: the cube he is on or hopping to, the one before, and the frame he leaves it.
Snake = tuple[int, int, int]


def snake_now(state: State) -> Snake | None:
    """Coily, once he stands on the bottom row to hatch and from then on."""
    _, kind, x_key, y_key, timer, row, col = SLOTS[0]
    cube = NUMBER.get((state[row], state[col]))
    if not state[SLOTS[0][0]] or state[kind] not in COILY or cube is None:
        return None
    still = state["freeze_timer"] if state["frozen"] else 0
    if state["coily"] != 2:
        # The purple ball stands on the bottom row until its timer runs out, then he hops.
        x, y = spot(CUBES[cube])
        lies = abs(x + BALL_X - state[x_key]) <= 2 and abs(y + BALL_Y - state[y_key]) <= 2
        return (cube, cube, state[timer] + still) if lies and CUBES[cube][0] == ROWS else None
    if state[timer] >= 16:
        return cube, cube, state[timer] - 16 + still
    air = air_frames(state["level"], state[kind])
    # The timer stands still in the air: his place tells how far he is, and where he came from.
    found = []
    for other in HOPS[cube].values():
        for frame in range(air + 1):
            x, y = in_air(CUBES[other], CUBES[cube], frame, air)
            off = abs(x + BALL_X - state[x_key]) + abs(y + BALL_Y - state[y_key])
            found.append((off, other, frame))
    _, before, frame = min(found)
    return cube, before, air - frame + COILY_STANDS + still


# Onto a disc: off the right or the left edge of the pyramid, by the numbers used for it here.
_OFF = {"up_right": -1, "up_left": -2}


def _place(at: int, to: int) -> Cube:
    """The cube a hop from `at` goes to, or where one would be off the edge."""
    if to >= 0:
        return CUBES[to]
    row, column = CUBES[at]
    return row - 1, column - 1 if to == _OFF["up_right"] else column


@lru_cache(maxsize=1 << 18)
def _chase(snake: Snake, at: int, to: int, frames: int, air: int) -> Snake | None:
    """Coily after Q*bert has hopped from `at` to `to`, or waited, for this many frames, with
    his time counted from then; None if they met."""
    cube, before, leaves = snake
    for frame in range(EVERY, frames + 1, EVERY):
        if frame >= leaves:
            prey = CUBES[to if to >= 0 and leaves > REACTS + AIR else at]
            before, cube = cube, NUMBER.get(coily_hop(CUBES[cube], prey), cube)
            leaves += air + COILY_STANDS
        x, y = in_air(CUBES[before], CUBES[cube], frame - (leaves - COILY_STANDS - air), air)
        my_x, my_y = in_air(CUBES[at], _place(at, to), max(0, frame - REACTS))
        if abs(x - my_x) <= TOUCH_X and abs(y - my_y) <= TOUCH_Y:
            return None
    return cube, before, leaves - frames


_WAYS = [(i, to) for i in range(len(CUBES)) for to in (i, *HOPS[i].values(), *_OFF.values())]
_WAY = {way: i for i, way in enumerate(_WAYS)}
_PLACES = np.array(
    [
        [in_air(CUBES[a], _place(a, b), max(0, n * EVERY - REACTS)) for a, b in _WAYS]
        for n in range(MOVE_SAMPLES)
    ]
)
# A wait ends long before a hop does, and nothing can touch him after it.
_PLACES[WAIT_FRAMES // EVERY + 1 :, [a == b for a, b in _WAYS]] = np.inf
# How many hops from each cube a way begins.
_AFTER = np.array([[DISTANCE[here][a] for a, _ in _WAYS] for here in range(len(CUBES))])


def _meetings(state: State, here: int) -> np.ndarray:
    """The chance that nothing meets Q*bert, by the wait he begins a move at and which of _WAYS
    it is. Those he cannot have got to by then are left at 1."""
    clear = np.ones((HORIZON // WAIT_FRAMES, len(_WAYS)))
    enemies = [
        (touch, [chance for chance, _ in ways], np.stack([way for _, way in ways], axis=1))
        for touch, ways in enemy_paths(state)
    ]
    for hops in range(HORIZON // HOP_FRAMES):
        near = np.flatnonzero(_AFTER[here] <= hops)
        begins = np.arange(hops * HOP_FRAMES, (hops + 1) * HOP_FRAMES, WAIT_FRAMES)
        samples = np.arange(MOVE_SAMPLES)[:, None] + begins // EVERY
        # By sample, begin, way of his and path of the enemy.
        x, y = np.moveaxis(_PLACES[:, None, near, None], -1, 0)
        for (touch_x, touch_y), chances, paths in enemies:
            there_x, there_y = np.moveaxis(paths[samples][:, :, None], -1, 0)
            met = (abs(x - there_x) <= touch_x) & (abs(y - there_y) <= touch_y)
            met = met.any(axis=0)
            # One path after the other: rounding depends on the order, and trained nets on it.
            hit = sum(chance * met[..., i] for i, chance in enumerate(chances))
            clear[begins[0] // WAIT_FRAMES : begins[-1] // WAIT_FRAMES + 1, near] *= 1 - hit
    return clear


def chances(state: State) -> list[tuple[float, float]]:
    """For noop and then each of MOVES: the chance to live through the move, and to live through
    it and the best moves after it for HORIZON frames in all. Zeros where there is no such hop."""
    cube = cube_at(state)
    if not on_pyramid(cube):
        return [(0.0, 0.0)] * (1 + len(MOVES))
    here = NUMBER[cube]
    clear, rides = _meetings(state, here), set(discs(state))
    air = air_frames(state["level"], state[SLOTS[0][1]])
    known: dict[tuple[int, int, Snake | None], float] = {}

    def move(at: int, to: int, begin: int, snake: Snake | None, frames: int) -> tuple[float, float]:
        chance = float(clear[begin // WAIT_FRAMES, _WAY[at, to]])
        if snake is not None and chance:
            snake = _chase(snake, at, to, frames, air)
            if snake is None:
                chance = 0.0
        return chance, chance and chance * live(to, begin + frames, snake)

    def live(at: int, begin: int, snake: Snake | None) -> float:
        if begin >= HORIZON or at < 0:
            return 1.0
        key = (at, begin, snake)
        if key not in known:
            waits = best = move(at, at, begin, snake, WAIT_FRAMES)[1]
            off = [_OFF[name] for cube, name in rides if cube == at]
            for to in (*HOPS[at].values(), *off):
                if best < 1.0:
                    hops = move(at, to, begin, snake, HOP_FRAMES)[1]
                    best = max(best, (1 - STICKS) * hops + STICKS * waits)
            known[key] = best
        return known[key]

    snake = snake_now(state)
    waits = move(here, here, 0, snake, WAIT_FRAMES)
    found = [waits]
    for name in MOVES:
        to = _OFF[name] if (here, name) in rides else HOPS[here].get(name)
        if to is None:
            found.append((0.0, 0.0))
            continue
        hops = move(here, to, 0, snake, HOP_FRAMES)
        found.append((hops[0], (1 - STICKS) * hops[1] + STICKS * waits[1]))
    return found
