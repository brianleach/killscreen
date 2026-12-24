"""The way over the elevator screen's top ledge on levels 4 and up, where springs come fast.

From R10 Mario climbs the ladder at x 179, walks left along the ledge and climbs the one at
x 147, with a spring on the ledge at any time. When the next ones come is known, and where each
goes from the pixel it comes in at, one of 16. So what every move is worth can be worked out
ahead: the chance of getting to the top, less a little for each step. That takes a few seconds and
36 MB for each of the four ways the springs can fall between two steps, once in a process.

Only what shows on the screen goes in: a spring that RAM holds before it can be seen counts as
one of those it can still be. Everything here was measured on MAME 0.289.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from killscreen.dkong_elevator_route import (
    DROP_FROM,
    LEDGES,
    SPRING_TOP,
    TABLE_LOW,
    State,
    on_elevators,
    spring_path,
    springs,
)

FROM_LEVEL = 4  # springs come every 100 frames on level 2 and every 80 on level 3
GAP = 60  # frames between springs
STEP = 4  # frames
PHASES = GAP // STEP
ENTRIES = 16  # a spring's first x is 248 to 263, which is 7
FIRST_X = 248
BOUNCE_FRAMES = 25
SHOWS_AT = 20  # pixels from FIRST_X to where a spring is seen
RECENT = 2  # springs that can touch him: the third last has dropped past R10
STICKY = 0.25  # how often the action before is played again
HURRY = 0.998  # what a step costs, or he would wait for the safest moment again and again
# A spring kills within 5 px sideways and 7 up or down. Mario's x is known to two thirds of a pixel.
HIT_X, HIT_Y = 6.7, 8
SETTLED = 1e-4  # the most a worth may still change from one round to the next

MOVES = ("noop", "left", "right", "up", "down")
NOOP, LEFT, RIGHT, UP, DOWN = range(len(MOVES))
# A jump still held when he lands moves him to its side.
HELD = {name: i for i, name in enumerate(MOVES)}
HELD |= {"jump": NOOP, "jump_left": LEFT, "jump_right": RIGHT}

# Where Mario can be: on R10, on the ladder up from it, on the top ledge, on the last ladder, at
# the top, or dead. A floor's places are thirds of a pixel, as he walks 2 px in 3 frames, and a
# ladder's are frames of climbing: 2 px every 5 up and every 4 down.
FOOT_X, LAST_X = 179, 147
FLOOR_Y, LOW, HIGH = LEDGES["R10"]
LEDGE_Y, LEDGE_LOW, LEDGE_HIGH = LEDGES["T"]
FLOOR = np.arange(3 * LOW, 3 * HIGH + 3)
LEDGE = np.arange(3 * LEDGE_LOW, 3 * LEDGE_HIGH + 3)
FIRST_RUNGS = FLOOR_Y - 2 - 2 * (np.arange(75) // 5)
LAST_RUNGS = np.maximum(LEDGE_Y - 2 * ((np.arange(77) + 3) // 5), LEDGE_Y - 30)
FIRST_LADDER = len(FLOOR)
ON_LEDGE = FIRST_LADDER + len(FIRST_RUNGS)
LAST_LADDER = ON_LEDGE + len(LEDGE)
TOP = LAST_LADDER + len(LAST_RUNGS)
DEAD = TOP + 1
PLACES = DEAD + 1


def _on(row: np.ndarray, x: int) -> int:
    """Where on a floor the middle of a pixel is."""
    return 3 * x + 1 - int(row[0])


def _down(rung: int) -> int:
    return rung - 1 - ((rung + 1) % 4 == 0)


def _next_place(place: int, move: int) -> int:
    """A frame on."""
    if place >= TOP:
        return place
    if place >= LAST_LADDER:
        rung = place - LAST_LADDER
        if move == UP:
            return place + 1
        if move == DOWN:
            return LAST_LADDER + _down(rung) if rung > 1 else ON_LEDGE + _on(LEDGE, LAST_X)
        return place
    if FIRST_LADDER <= place < ON_LEDGE:
        rung = place - FIRST_LADDER
        if move == UP:
            return place + 1 if place + 1 < ON_LEDGE else ON_LEDGE + _on(LEDGE, FOOT_X)
        if move == DOWN:
            return FIRST_LADDER + _down(rung) if rung > 1 else _on(FLOOR, FOOT_X)
        return place
    base, row = (0, FLOOR) if place < FIRST_LADDER else (ON_LEDGE, LEDGE)
    at = place - base
    x = row[at] // 3
    if move == LEFT:
        # The top ledge has a wall there.
        return place - 2 if at >= 2 else base if row is LEDGE else DEAD
    if move == RIGHT:
        return place + 2 if at + 2 < len(row) else DEAD
    if row is FLOOR:
        return FIRST_LADDER if move == UP and 177 <= x <= 182 else place
    if move == UP and 145 <= x <= 151:
        return LAST_LADDER
    if move == DOWN and 177 <= x <= 183:
        return ON_LEDGE - 1
    return place


def _spots() -> np.ndarray:
    """x and y of every place. The top and the dead are where no spring is."""
    rows = [(FLOOR / 3, FLOOR_Y), (FOOT_X, FIRST_RUNGS), (LEDGE / 3, LEDGE_Y), (LAST_X, LAST_RUNGS)]
    parts = [np.stack(np.broadcast_arrays(x, y), 1) for x, y in rows]
    return np.concatenate([*parts, np.full((2, 2), -500.0)])


def _ways() -> np.ndarray:
    """Where a step leads, by the frame, the move held before it, its own and the place. The
    game takes an input one frame late."""
    one = np.array([[_next_place(place, move) for place in range(PLACES)] for move in HELD_MOVES])
    ways = np.zeros((STEP, len(MOVES), len(MOVES), PLACES), dtype=np.int64)
    for before in HELD_MOVES:
        for move in HELD_MOVES:
            at = one[before]
            for frame in range(STEP):
                ways[frame, before, move] = at
                at = one[move][at]
    return ways


HELD_MOVES = range(len(MOVES))
SPOTS = _spots()
WAYS = _ways()


def _spring_spots() -> np.ndarray:
    """x and y of a spring, by where it came in and its age in frames."""
    spots = np.full((ENTRIES, RECENT * GAP + STEP, 2), -999.0)
    for entry in range(ENTRIES):
        path = spring_path((FIRST_X + entry) % 256, SPRING_TOP, TABLE_LOW)
        spots[entry, 1:] = path[: spots.shape[1] - 1]
    spots[..., 0] -= 256 * (spots[..., 0] >= 240)
    return spots


SPRING_SPOTS = _spring_spots()


def _lives(since: int, ways: np.ndarray) -> np.ndarray:
    """Whether he gets through a step on each of `ways`, by which spring (the last, which came
    `since` frames ago, or the one before) and where it came in."""
    lives = np.ones((RECENT, *ways.shape[1:], ENTRIES), dtype=bool)
    for back in range(RECENT):
        for frame in range(STEP):
            age = back * GAP + since + frame + 1
            apart = np.abs(SPOTS[ways[frame], None] - SPRING_SPOTS[:, age])
            lives[back] &= ~((apart[..., 0] < HIT_X) & (apart[..., 1] < HIT_Y))
    return lives


def _hidden(age: int) -> np.ndarray:
    """The entries at which a spring this old does not show yet."""
    return np.arange(ENTRIES) + 2 * age < SHOWS_AT


def _after(worth: np.ndarray, phase: int) -> np.ndarray:
    """What the places are worth at the end of a step from this phase."""
    if phase + 1 < PHASES:
        return worth[phase + 1]
    # Another spring comes, anywhere, and the last is now the one before.
    return np.broadcast_to(worth[0].mean(2)[..., None], worth.shape[1:])


@lru_cache
def crossing_table(offset: int) -> np.ndarray:
    """What every place is worth, by step since the last spring came, place, the move held and
    where the last two springs came in, for springs that come `offset` frames before a step."""
    lives = [_lives(phase * STEP + offset, WAYS) for phase in range(PHASES)]
    moves = len(MOVES)
    worth = np.zeros((PHASES, PLACES, moves, ENTRIES, ENTRIES), dtype=np.float32)
    worth[:, TOP] = 1
    change = 1.0
    while change > SETTLED:
        was = worth[0].copy()
        for phase in reversed(range(PHASES)):
            after = _after(worth, phase)
            hidden = _hidden(phase * STEP + offset)
            new = np.empty_like(worth[phase])
            for before in range(moves):
                last, older = lives[phase][:, before]
                got = np.stack(
                    [
                        after[WAYS[-1, before, move], move]
                        * (last[move][:, :, None] & older[move][:, None, :])
                        for move in range(moves)
                    ]
                )
                best = got.max(0)
                if hidden.any():
                    unseen = got[:, :, hidden]
                    move = unseen.mean(2).argmax(0)[None, :, None]
                    best[:, hidden] = np.take_along_axis(unseen, move, 0)[0]
                new[:, before] = (1 - STICKY) * best + STICKY * got[before]
            new *= HURRY
            new[TOP], new[DEAD] = 1, 0
            worth[phase] = new
        change = np.abs(worth[0] - was).max()
    return worth


def spring_clock(state: State) -> tuple[int, list[int | None]] | None:
    """Frames since the last spring came, seen or not, and where the last two came in. None
    without a spring to tell by."""
    ages = {}
    for x, y, arc in springs(state).values():
        in_bounce = (arc - TABLE_LOW) % BOUNCE_FRAMES
        if y > SPRING_TOP or (in_bounce == 0 and x >= DROP_FROM):  # it drops, and x stands still
            age = 4 * BOUNCE_FRAMES + (y - SPRING_TOP) // 3
            ages[age] = x - (FIRST_X + 8 * BOUNCE_FRAMES) % 256
            continue
        for age in range(in_bounce, 4 * BOUNCE_FRAMES, BOUNCE_FRAMES):
            entry = (x - FIRST_X - 2 * age) % 256
            if entry < ENTRIES:
                ages[age] = entry
    if not ages:
        return None
    since = min(ages) % GAP
    return since, [ages.get(since + back * GAP) for back in range(RECENT)]


def _locate(state: State, guess: int | None) -> int | None:
    """Mario's place. RAM has whole pixels and rungs: `guess`, where the last step should have
    taken him, tells the rest."""
    x, y = state["mario_x"], state["mario_y"]
    if state["mario_jumping"]:
        return None
    if state["mario_on_ladder"]:
        ladders = {FOOT_X: (FIRST_LADDER, FIRST_RUNGS), LAST_X: (LAST_LADDER, LAST_RUNGS)}
        base, rungs = ladders.get(x, (0, np.zeros(0)))
        near = base + np.flatnonzero(rungs == y)
        if not len(near):
            return None
        return int(near[np.abs(near - (guess or 0)).argmin()])
    floors = {FLOOR_Y: (0, FLOOR), LEDGE_Y: (ON_LEDGE, LEDGE)}
    base, row = floors.get(y, (0, FLOOR[:0]))
    if not len(row) or not row[0] <= 3 * x <= row[-1]:
        return None
    if guess is not None and base <= guess < base + len(row) and row[guess - base] // 3 == x:
        return guess
    return base + _on(row, x)


class Crossing:
    """Follows Mario over the ledge: ask it for every state, with the action played last."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.place: int | None = None
        self.held = NOOP

    def worths(self, state: State, last: str) -> dict[str, float] | None:
        """What each move is worth, or None anywhere else."""
        guess, before = None, HELD[last]
        if self.place is not None:
            guess = int(WAYS[-1, self.held, before, self.place])
        self.place, self.held = None, before
        if state["level"] < FROM_LEVEL or not on_elevators(state):
            return None
        clock = spring_clock(state)
        if clock is None:
            return None
        self.place = _locate(state, guess)
        if self.place is None:
            return None
        since, (entry, older) = clock
        if entry is None and not _hidden(since).any():
            return None  # no spring came when one was due: there is no place it can be in
        phase, offset = divmod(since, STEP)
        last_one = _hidden(since) if entry is None else np.array([entry])
        # A life's first spring has none before it, and one is counted at the first place.
        # That lasts a second, long before Mario gets here.
        older = older or 0
        after = _after(crossing_table(offset), phase)
        ways = WAYS[:, before, :, self.place]
        lives = _lives(since, ways)
        worth = after[ways[-1], HELD_MOVES][:, last_one, older]
        worth = worth * lives[0][:, last_one] * lives[1][:, older, None]
        return dict(zip(MOVES, worth.mean(1).tolist(), strict=True))
