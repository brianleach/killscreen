"""Donkey Kong Jr.'s chains: the shortest way to push all six keys home, one step at a time.

Costs are frames. All numbers were measured on MAME 0.289; x and y are Junior's RAM position.
A key rises 16 pixels above a Junior who climbs under it and stays where he leaves it. With a
hand on each of two chains he climbs twice as fast and pushes the keys of both. He slides down
one chain three times as fast as two.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache, partial

from killscreen.dkongjr_start import CHAINS, PLAYING

State = dict[str, int]

# The actions of games/dkongjr.toml, in its order.
MOVES = ("noop", "left", "right", "up", "down", "jump", "jump_left", "jump_right")

CHAIN_X = tuple(43 + 24 * i for i in range(8))
# The chain each key hangs on, by its number in the block records.
KEY_CHAIN = (7, 0, 5, 2, 4, 3)
KEY_Y = 216  # where a key hangs at first
KEY_HOME = 91  # a key above this is in its lock
TOP_Y = 100  # Junior's y when the keys above him are home
FLOOR_Y = 240
DEADLY = 24  # a drop of so many pixels kills

# Places on the chains from left to right. Each chain has one on its left (3 * chain), one on its
# right, and one between it and the next with a hand on both. A side press takes him one on.
LAST_PLACE = 3 * len(CHAIN_X) - 2
SHIFT = 12
CLIMB, CLIMB_ONE, SLIDE, WALK = 5 / 3, 7 / 2, 2 / 3, 4 / 3  # frames a pixel
GRAB = 30  # from standing under a chain to a hand on two

# Snapjaws go along the top, down a chain to its end and up it again three times slower. At the
# top of each chain the game tosses a coin whether one goes down.
JAW_TOP, JAW_END = 64, 224
JAW_SPEED = (0.5, 0.5, 0.625, 0.75, 0.75, 0.875)  # pixels a frame by difficulty, not climbing
SNAPJAWS = tuple(
    tuple(f"snapjaw_{i}_{part}" for part in ("active", "x", "y", "dir")) for i in range(5)
)
BIRDS = tuple(tuple(f"bird_{i}_{part}" for part in ("active", "x", "y", "dir")) for i in range(10))
# Birds fly a pixel a frame: right along the top, down, left along a row, down, right along a row
# further down, down, and left along a last row. A bird's slot decides its first row.
BIRD_LEFT, BIRD_RIGHT, BIRD_TOP, BIRD_GONE = 31, 223, 66, 8
FIRST_ROW = {5: 104, 3: 112, 2: 96}  # by slots from the last, or that less 5; 120 for the others
SECOND_ROW = 51  # below the first
LAST_ROW = (45, 66)  # below the second, on level 1 and later
# How many birds there are on levels 1, 2 and later.
FLOCK = (6, 8, 10)
# An enemy hits from so many pixels left and right of Junior's x, and above and below his y. On
# one chain his body hangs to the side he is on.
JAW_REACH, BIRD_REACH = ((-3, 13), (-9, 7)), ((-5, 17), (-11, 10))
SPARE = 3  # pixels kept from an enemy
LOOK, LOOK_STEP = 80, 4  # frames he looks ahead for one in his way
FAR = 4  # places he looks to each side for a way out
# What the critic learns: a frame of the shortest way done, a lost life and the clear.
FRAME, LOST, CLEARED = 0.01, -5.0, 10.0

Keys = tuple[int | None, ...]
Reach = tuple[tuple[int, int], tuple[int, int]]
Paths = list[list[tuple[float, float, Reach]]]
Way = Callable[[int], tuple[float, float]]  # where an enemy is so many frames on


def on_chains(state: State) -> bool:
    """Whether Junior can be moved on the chains, with a key still to push."""
    return (
        state["screen"] == CHAINS
        and state["step"] == PLAYING
        and state["junior_alive"] > 0
        and state["keys_left"] > 0
    )


def keys(state: State) -> Keys:
    """The y of the key on each chain, None for one that is home or was never there."""
    heights: list[int | None] = [None] * len(CHAIN_X)
    for i, chain in enumerate(KEY_CHAIN):
        if state[f"block_{i}_y"] >= KEY_HOME:
            heights[chain] = state[f"block_{i}_y"]
    return tuple(heights)


def place(state: State) -> int:
    """Where a Junior on the chains is."""
    chain, between = divmod(state["junior_x"] - CHAIN_X[0] + 6, 24)
    if between >= 12:
        return 3 * chain + 2
    return 3 * chain + (0 if state["junior_faces_right"] else 1)


def held(at: int) -> tuple[int, ...]:
    """The chains he has a hand on at a place."""
    return (at // 3, at // 3 + 1) if at % 3 == 2 else (at // 3,)


def lowest(heights: Keys, stand: int) -> int | None:
    """The y of the lowest key on the chains held at a place."""
    return max((heights[c] for c in held(stand) if heights[c] is not None), default=None)


def stands(heights: Keys) -> list[int]:
    """The places to climb from that push a key."""
    return [at for at in range(1, LAST_PLACE) if lowest(heights, at) is not None]


def _pushed(heights: Keys, stand: int) -> Keys:
    # Rounded, so that the ways after this one are worked out once for a few heights.
    return tuple(
        None if y is None or chain in held(stand) else -(-y // 8) * 8
        for chain, y in enumerate(heights)
    )


def _climb(at: int, y: int, heights: Keys, stand: int) -> float:
    low = lowest(heights, stand)
    assert low is not None
    shifts, slide = abs(stand - at), max(0, low - y)
    if slide and at == stand:
        shifts = 2  # to another chain and back
    pixel = CLIMB if stand % 3 == 2 else CLIMB_ONE
    return SHIFT * shifts + SLIDE * slide + pixel * max(0, max(y, low) - TOP_Y)


@lru_cache(maxsize=1 << 16)
def _rest(at: int, heights: Keys) -> float:
    """Frames for the other keys, once he is at the top, by climbs with two hands alone."""
    return min(
        (
            _climb(at, TOP_Y, heights, stand) + _rest(stand, _pushed(heights, stand))
            for stand in range(2, LAST_PLACE, 3)
            if lowest(heights, stand) is not None
        ),
        default=0.0,
    )


def _blocked(state: State, stand: int, y: int) -> float:
    """Frames until no snapjaw climbs the chains held at `stand` ahead of a Junior at y. There
    is no way past one but aside, and it climbs three times slower than he does."""
    ahead = [
        3 * (state[jy] - JAW_TOP) / jaw_speed(state)
        for active, jx, jy, way in SNAPJAWS
        if state[active] and state[way] == 8 and state[jy] < y
        if state[jx] in [CHAIN_X[chain] for chain in held(stand)]
    ]
    return max(ahead, default=0.0)


def stand_cost(state: State, stand: int) -> float:
    """Frames left if the keys over `stand` are the next."""
    heights, x, y = keys(state), state["junior_x"], state["junior_y"]
    if state["junior_on_vine"]:
        climb = _climb(place(state), y, heights, stand)
    else:
        walk = min(abs(x - CHAIN_X[chain]) for chain in held(stand))
        climb = WALK * walk + GRAB + _climb(stand, FLOOR_Y - 3, heights, stand)
    from_y = max(y, lowest(heights, stand) or 0)
    return max(climb, _blocked(state, stand, from_y)) + _rest(stand, _pushed(heights, stand))


def next_stand(state: State) -> int:
    """The place to climb from next."""
    return min(stands(keys(state)), key=lambda stand: stand_cost(state, stand))


def frames_left(state: State) -> float:
    """Frames the shortest way still takes from wherever Junior is."""
    return min((stand_cost(state, stand) for stand in stands(keys(state))), default=0.0)


def grabs(x: int, faces_right: bool, chain: int) -> bool:
    """Whether a jump from x on the floor takes hold of a chain."""
    ahead = (CHAIN_X[chain] - x) * (1 if faces_right else -1)
    return -3 <= ahead <= 12 if faces_right else -2 <= ahead <= 13


def _from_floor(state: State, stand: int, last: str) -> str:
    if state["junior_jumping"]:
        return "noop"  # nothing steers him in the air
    x, faces_right = state["junior_x"], state["junior_faces_right"] > 0
    if any(grabs(x, faces_right, chain) for chain in held(stand)):
        # The game jumps only when the button goes down.
        return "noop" if last.startswith("jump") else "jump"
    to = min(held(stand), key=lambda chain: abs(CHAIN_X[chain] - x))
    return "right" if CHAIN_X[to] > x else "left"


def slides_free(heights: Keys, at: int, y: int) -> bool:
    """Whether he can slide from y down the one chain he holds without dragging its key down."""
    key = heights[at // 3]
    return at % 3 != 2 and (key is None or key < y - 9)


def shift(at: int, to: int) -> str:
    return "right" if to > at else "left"


def next_move(state: State, stand: int, last: str) -> str:
    """The move that brings Junior on toward the keys over `stand`."""
    if not state["junior_on_vine"]:
        return _from_floor(state, stand, last)
    at, y, heights = place(state), state["junior_y"], keys(state)
    low = lowest(heights, stand)
    assert low is not None
    if y < low:
        free = [to for to in range(1, LAST_PLACE) if slides_free(heights, to, y)]
        to = min(free, key=lambda to: (abs(to - at), abs(to - stand)))
        return "down" if to == at else shift(at, to)
    return shift(at, stand) if at != stand else "up"


def guard(move: str, state: State) -> str:
    """The move, unless it would let Junior go of the last chain on a side from a height that
    kills. A press that sticks goes one place further, so he stops a place before."""
    # He falls a few pixels less or more than he stands above the floor, so 6 are kept in hand.
    if not state["junior_on_vine"] or FLOOR_Y - state["junior_y"] < DEADLY - 6:
        return move
    at = place(state)
    if (move.endswith("left") and at <= 1) or (move.endswith("right") and at >= LAST_PLACE - 1):
        return "noop"
    return move


def jaw_speed(state: State) -> float:
    return JAW_SPEED[min(state["difficulty"], len(JAW_SPEED) - 1)]


def first_row(state: State, slot: int) -> int:
    """The y at which a bird that comes down from the top turns to fly left."""
    from_last = FLOCK[min(state["level"], len(FLOCK)) - 1] - slot
    if from_last == 2:
        # This one turns at Junior's height if he is there.
        return state["junior_y"] if 88 <= state["junior_y"] <= 120 else 120
    return FIRST_ROW.get(from_last, FIRST_ROW.get(from_last - 5, 120))


def bird_way(state: State, slot: int, frames: int) -> tuple[int, int]:
    """Where a bird is so many frames on."""
    x, y, way = (state[key] for key in BIRDS[slot][1:])
    first = first_row(state, slot)
    if way == 0 and y < 160:
        first = y
    elif way == 2:
        first = y - SECOND_ROW
    second = first + SECOND_ROW
    last = second + LAST_ROW[state["level"] > 1]
    corners = [(BIRD_RIGHT, BIRD_TOP), (BIRD_RIGHT, first), (BIRD_LEFT, first)]
    corners += [(BIRD_LEFT, second), (BIRD_RIGHT, second), (BIRD_RIGHT, last), (BIRD_GONE, last)]
    passed = {1: 0, 4: 1, 0: 2 if y < 160 else 6, 8: 3, 2: 4, 16: 5}[way]
    for to_x, to_y in corners[passed:]:
        far = abs(to_x - x) + abs(to_y - y)
        if frames < far:
            return x + (to_x - x) * frames // far, y + (to_y - y) * frames // far
        x, y, frames = to_x, to_y, frames - far
    return 0, 0  # it leaves the screen


def jaw_way(state: State, slot: int, frames: int) -> tuple[float, float]:
    """Where a snapjaw is so many frames on, if it goes past the chains it comes to."""
    x, y, way = (state[key] for key in SNAPJAWS[slot][1:])
    pixels = jaw_speed(state) * frames
    if way == 4:
        beyond = max(0.0, y + pixels - JAW_END)
        return x, min(y + pixels, JAW_END) - beyond / 3
    if way == 8:
        return x, max(JAW_TOP, y - pixels / 3)
    return x + (pixels if way == 1 else -pixels), y


def enemies(state: State) -> list[tuple[Way, Reach]]:
    """Where each enemy will be, and how far it hits."""
    return [
        (partial(way, state, slot), reach)
        for kind, way, reach in ((SNAPJAWS, jaw_way, JAW_REACH), (BIRDS, bird_way, BIRD_REACH))
        for slot, (active, *_) in enumerate(kind)
        if state[active]
    ]


def paths(state: State) -> Paths:
    """The enemies' x, y and reach every LOOK_STEP frames, from now on."""
    around = enemies(state)
    return [[(*way(frame), reach) for way, reach in around] for frame in range(0, LOOK, LOOK_STEP)]


def _met(x: int, y: float, body: int, others: list[tuple[float, float, Reach]], spare: int) -> bool:
    """Whether an enemy is within reach of Junior and `spare` pixels more. His body hangs to one
    side of the chain, -1 left and 1 right, or with a hand on two between them, 0."""
    for enemy_x, enemy_y, ((behind, before), (above, below)) in others:
        if above - spare <= enemy_y - y <= below + spare:
            away = (enemy_x - x) * (body or 1)
            if (-before if body == 0 else behind) - spare <= away <= before + spare:
                return True
    return False


def met_after(state: State, move: str, places: int, others: Paths, spare: int) -> int:
    """Frames until an enemy is on a Junior on the chains who keeps to `move`, or goes so many
    places to that side; at most LOOK."""
    y0, at = state["junior_y"], place(state)
    two = at % 3 == 2
    climb = {"up": -1 / (CLIMB if two else CLIMB_ONE), "down": 1 / (CLIMB if two else SLIDE)}
    side = {"left": -1, "right": 1}.get(move, 0)
    for step, near in enumerate(others):
        frame = step * LOOK_STEP
        y = max(y0 + climb.get(move, 0.0) * frame, TOP_Y - 4)
        # A shift takes SHIFT frames at most, and fewer if he has hung still before it.
        for shifts in {frame // SHIFT, (frame + SHIFT - LOOK_STEP) // SHIFT}:
            now = at + side * min(places, shifts)
            x = CHAIN_X[0] + 24 * (now // 3) + 12 * (now % 3 == 2)
            if _met(x, y, (-1, 1, 0)[now % 3], near, spare):
                return frame
    return LOOK


def sideways(at: int) -> list[tuple[str, int]]:
    """The moves of one to FAR places that keep him off the outer sides, where he would let go."""
    left, right = min(FAR, at - 1), min(FAR, LAST_PLACE - 1 - at)
    return [("left", n + 1) for n in range(left)] + [("right", n + 1) for n in range(right)]


def dodge(move: str, state: State) -> str:
    """A guarded move, unless it runs into an enemy: then the one that meets none for longest."""
    if not state["junior_on_vine"]:
        return move
    others = paths(state)
    # Asked first: among ways that all meet nothing, the one below could be another.
    if met_after(state, move, 1, others, SPARE) == LOOK:
        return move
    ways = [(way, 1) for way in (move, "noop", "down", "up")] + sideways(place(state))
    return max(
        ways,
        key=lambda way: (met_after(state, *way, others, SPARE), met_after(state, *way, others, 0)),
    )[0]


def plain_walk(state: State, last: str) -> str:
    """The shortest way with the guard, minding the enemies in sight."""
    return dodge(guard(next_move(state, next_stand(state), last), state), state)


def chains_reward(before: State, state: State) -> tuple[float, bool]:
    """What a step from a state in play earned, and whether it ended the life or the screen."""
    if on_chains(state):
        return FRAME * (frames_left(before) - frames_left(state)), False
    # The count of keys is 0 as well while a new life is set up.
    cleared = state["keys_left"] == 0 and state["lives"] == before["lives"]
    return (CLEARED if cleared else LOST), True
