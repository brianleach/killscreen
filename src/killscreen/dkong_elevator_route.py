"""Donkey Kong's elevator screen as a map: ledges, ladders, lifts and springs, the plain way to
the top, and the rules that keep Mario on what he stands on.

Costs are frames: a pixel of floor takes 1.5, a pixel of ladder 2.5. All numbers were measured on
MAME 0.289; x and y are Mario's RAM position.
"""

from __future__ import annotations

from killscreen.dkong_rom import motion_tables
from killscreen.dkong_route import CLEARED, LOST, State, playing

ELEVATOR_SCREEN = 3

# name: (y standing, lowest x, highest x). Past an open end he falls, and 15 px or more kills.
LEDGES = {
    "A0": (224, 21, 43),
    "A1": (184, 21, 43),
    "A2": (128, 21, 43),
    "C0": (200, 76, 107),
    "C1": (128, 68, 107),
    "R1": (224, 132, 163),
    "R2": (216, 164, 187),
    "R3": (208, 188, 211),
    "R4": (200, 212, 234),
    "R5": (176, 220, 234),
    "R6": (168, 196, 219),
    "R7": (136, 196, 234),
    "R8": (96, 220, 234),
    "R9": (104, 196, 219),
    "R10": (112, 172, 195),
    "B1": (120, 140, 171),
    "B2": (152, 148, 171),
    "B3": (160, 172, 195),
    "T": (80, 109, 187),
    "G": (48, 104, 151),
}
# Ends with a wall.
WALLS = {("A0", -1), ("A1", -1), ("A2", -1), ("R4", 1), ("R5", 1), ("R7", 1), ("R8", 1)}
WALLS |= {("T", -1), ("G", -1), ("G", 1)}
# x, ledge at the foot, ledge at the top
LADDERS = (
    (27, "A0", "A1"),
    (35, "A1", "A2"),
    (83, "C0", "C1"),
    (99, "C0", "C1"),
    (227, "R4", "R5"),
    (203, "R6", "R7"),
    (227, "R7", "R8"),
    (179, "R10", "T"),
    (155, "B2", "B1"),
    (147, "T", "G"),
)
# x of the lifts going up and of those going down. A lift moves a pixel every other frame and
# holds Mario up to LIFT_REACH px from its middle. He dies at the top of one and the foot of the
# other.
UP_X, DOWN_X = 55, 119
LIFT_REACH = 11
LIFT_TOP = 12  # Mario stands this far above a lift's y
# Jumps between ledges: ledge -> (side, lowest and highest x to jump from, ledge he lands on)
JUMPS = {
    "R1": ("right", 149, 158, "R2"),
    "R2": ("right", 171, 183, "R3"),
    "R3": ("right", 195, 207, "R4"),
    "R5": ("left", 222, 232, "R6"),
    "R8": ("left", 222, 232, "R9"),
    "R9": ("left", 199, 214, "R10"),
    "B1": ("right", 157, 168, "R10"),
    "B3": ("right", 176, 191, "R6"),
}
JUMP_FRAMES = 45  # a jump and its landing
JUMP = 21  # pixels a jump carries
WALK, CLIMB = 1.5, 2.5
STRIDE = 8 / 3  # pixels walked in a step of 4 frames
# What the second fireball's ledges, R6 to R8, count for on top of their length.
RISK = 100
FALLING = 1500.0  # frames left for a Mario with nothing under him

SPRINGS = tuple(
    tuple(f"spring_{i}_{part}" for part in ("status", "x", "y", "arc")) for i in range(10)
)
LIFTS = tuple(tuple(f"lift_{i}_{part}" for part in ("status", "x", "y")) for i in range(6))
# The two fireballs. One keeps to C0 and C1 and the ladders between, the other to R6, R7 and R8.
FIREBALLS = tuple(tuple(f"fireball_{i}_{part}" for part in ("status", "x", "y")) for i in range(2))


def on_elevators(state: State) -> bool:
    """Whether Mario can be moved on the elevator screen."""
    return state["screen"] == ELEVATOR_SCREEN and playing(state)


def fireballs(state: State) -> list[tuple[int, int]]:
    return [(state[x], state[y]) for status, x, y in FIREBALLS if state[status]]


def lift_heights(state: State, column: int) -> list[int]:
    """Where Mario would stand on each lift of a column."""
    return [state[y] - LIFT_TOP for on, x, y in LIFTS if state[on] and state[x] == column]


def ledge_at(x: int, y: int) -> str | None:
    """The ledge Mario stands on."""
    for name, (at, low, high) in LEDGES.items():
        if at == y and low <= x <= high:
            return name
    return None


def ledge_under(x: int, y: int) -> str | None:
    """The highest ledge under a spot."""
    under = [
        (at, name) for name, (at, low, high) in LEDGES.items() if low <= x <= high and at >= y - 2
    ]
    return min(under)[1] if under else None


def ladder_at(x: int, y: int) -> tuple[int, str, str] | None:
    """The ladder a climbing Mario is on."""
    for ladder in LADDERS:
        at, foot, top = ladder
        if abs(at - x) <= 4 and LEDGES[top][0] - 2 <= y <= LEDGES[foot][0] + 2:
            return ladder
    return None


# -- the way up ------------------------------------------------------------


def _outside(value: float, low: float, high: float) -> float:
    return max(low - value, value - high, 0)


def ledge_cost(name: str, x: float) -> float:
    """Frames to the top from x on a ledge."""
    if name == "G":
        return 0.0
    if name == "T":
        return WALK * abs(x - 147) + 32 * CLIMB
    if name == "R10":
        return WALK * abs(x - 179) + 32 * CLIMB + ledge_cost("T", 179)
    if name in JUMPS:
        side, low, high, to = JUMPS[name]
        land = min(max(x, low), high) + (JUMP if side == "right" else -JUMP)
        risk = RISK if name == "R5" else 0
        return WALK * _outside(x, low, high) + JUMP_FRAMES + risk + ledge_cost(to, land)
    if name == "R4":
        return WALK * abs(x - 227) + 24 * CLIMB + ledge_cost("R5", 227)
    if name == "R6":
        return WALK * abs(x - 203) + 32 * CLIMB + ledge_cost("R7", 203)
    if name == "R7":
        return WALK * abs(x - 227) + 40 * CLIMB + ledge_cost("R8", 227)
    if name == "B2":
        return WALK * abs(x - 155) + 32 * CLIMB + ledge_cost("B1", 155)
    if name == "C1":
        # Getting on is worth it even when he lands too low for B1 and has to take the stairs:
        # the fireball is here. The wait is half the 104 frames between lifts.
        return WALK * _outside(x, 93, 97) + 52 + JUMP_FRAMES + lift_cost(120, 140)
    if name == "C0":
        return WALK * min(abs(x - 83), abs(x - 99)) + 72 * CLIMB + ledge_cost("C1", 94)
    if name == "A0":  # by A1, where he can wait for the fireball on C1 in safety
        return WALK * abs(x - 27) + 40 * CLIMB + ledge_cost("A1", 27)
    if name == "A1":
        return WALK * _outside(x, 30, 41) + 30 + JUMP_FRAMES + lift_cost(58, 184)
    return WALK * abs(x - 35) + 56 * 2.0 + ledge_cost("A1", 35)  # A2


def lift_cost(x: float, y: float) -> float:
    """Frames to the top from a lift."""
    if x < 87:
        if y < 115:
            return FALLING
        return 2 * max(0, y - 134) + WALK * _outside(x, 58, 64) + JUMP_FRAMES + ledge_cost("C1", 82)
    if y <= 128:
        return WALK * _outside(x, 124, 130) + JUMP_FRAMES + ledge_cost("B1", 146)
    if y <= 152:
        return (
            2 * max(0, 142 - y) + WALK * _outside(x, 126, 130) + JUMP_FRAMES + ledge_cost("B2", 151)
        )
    return 2 * max(0, 212 - y) + JUMP_FRAMES + ledge_cost("R1", 145)


def frames_left(state: State) -> float:
    """Frames the plain way still takes from wherever Mario is."""
    x, y = state["mario_x"], state["mario_y"]
    ladder = ladder_at(x, y) if state["mario_on_ladder"] else None
    if ladder:
        at, foot, top = ladder
        down = 2 * (LEDGES[foot][0] - y) + ledge_cost(foot, at)
        return min(CLIMB * (y - LEDGES[top][0]) + ledge_cost(top, at), down)
    if state["mario_on_lift"]:
        return lift_cost(x, y)
    name = ledge_at(x, y) or ledge_under(x, y)
    return ledge_cost(name, x) if name else FALLING


CLEARED_STEP = 0x16  # the game's step once Mario has reached the top


def elevator_reward(before: State, state: State) -> tuple[float, bool]:
    """What a step from a state in play earned, and whether it ended the life or the screen."""
    if state["step"] == CLEARED_STEP or state["screen"] != before["screen"]:
        return CLEARED, True
    return (0.0, False) if on_elevators(state) else (LOST, True)


# -- springs ---------------------------------------------------------------

# A spring moves 2 px right a frame and bounces, again and again, until it comes
# down at x 183 or more; then it drops 3 px a frame. The changes of y are the game's table at
# $39AA, which `dkong_rom` reads from the ROM.
TABLE_LOW = 0xAA
SPRING_TOP = 80  # y at the foot of a bounce
DROP_FROM = 183
SPRING_END = 246
# Closer than this on both axes and Mario dies.
HIT_X, HIT_Y = 8, 8
LOOK = 190  # frames of flight worked out ahead

Path = list[tuple[float, float]]


def spring_path(x: int, y: int, arc: int) -> Path:
    """Where a spring will be, frame by frame, until it leaves the screen."""
    bounce = motion_tables()["spring_arc"]
    at = (arc - TABLE_LOW) % 256
    # New ones come in at x 248 to 7, so one at the start of a bounce here is about to drop.
    falling = y > SPRING_TOP + 2 or (at == 0 and DROP_FROM <= x < 240)
    path = []
    for _ in range(LOOK):
        if falling:
            y += 3
        else:
            x = (x + 2) % 256
            if at >= len(bounce):
                at, falling = 0, DROP_FROM <= x < 240
            else:
                y += bounce[at]
                at += 1
        if y > SPRING_END:
            break
        path.append((x, y))
    return path


def springs(state: State) -> dict[int, tuple[int, int, int]]:
    """Each spring's place, on the screen and in its bounce, by slot. RAM holds a new one for
    up to 11 frames before any of it shows at the left edge, at x 13 or 14: it is left out until
    x 12, so for all but the last frame of that."""
    return {
        slot: (state[x], state[y], state[arc])
        for slot, (on, x, y, arc) in enumerate(SPRINGS)
        if state[on] and 12 <= state[x] < 240
    }


def spring_paths(state: State) -> list[Path]:
    return [spring_path(*spring) for spring in springs(state).values()]


def clear(way: Path, paths: list[Path], delays: tuple[int, ...], margin: int) -> bool:
    """Whether the springs miss a Mario who follows `way`, a spot a frame, however many frames
    late he starts."""
    for wait in delays:
        for path in paths:
            for t, (spring_x, spring_y) in enumerate(path):
                at = t - wait
                if at >= len(way):
                    break
                x, y = way[max(at, 0)]
                if abs(spring_x - x) < HIT_X + margin and abs(spring_y - y) < HIT_Y + margin:
                    return False
    return True


def _stroll(x: float, to: float, y: float) -> Path:
    frames = int(abs(to - x) * WALK)
    return [(x + (to - x) * t / max(frames, 1), y) for t in range(1, frames + 1)]


def _climb(x: float, y: float, to: float) -> Path:
    frames = int(abs(to - y) * CLIMB)
    return [(x, y + (to - y) * t / max(frames, 1)) for t in range(1, frames + 1)]


def _leap(x: float, y: float, sign: int, to: float) -> Path:
    way = []
    for t in range(1, 43):
        high = y - 1.28 * t + 0.0305 * t * t
        if t > JUMP and high >= to:
            break
        way.append((x + sign * t / 2, high))
    return way + [(x + sign * JUMP, to)] * 6


# -- the plain way's moves -------------------------------------------------


def _walk_to(x: int, to: float, near: int) -> str:
    return "noop" if abs(x - to) <= near else "right" if x < to else "left"


def _dodge(x: int, y: int, name: str, paths: list[Path]) -> str:
    """Stay, or go to an end of the ledge that the springs miss."""
    _, low, high = LEDGES[name]
    for to in (x, low + 4, high - 4):
        if clear((_stroll(x, to, y) + [(to, y)] * 60)[:60], paths, (0, 5), 1):
            return _walk_to(x, to, 1)
    return "noop"


def _spring_climb(x: int, y: int, paths: list[Path]) -> str | None:
    """Up or down the two ladders in the springs' way."""
    if abs(x - 203) <= 4 and 136 <= y <= 168:
        up = _climb(203, y, 136) + _stroll(203, 219, 136)
        down = _climb(203, y, 168) + _stroll(203, 213, 168)
        late = (0, 5)
    elif abs(x - 147) <= 4 and y <= 80:
        up, down, late = _climb(147, y, 48), _climb(147, y, 80) + _stroll(147, 175, 80), (0,)
    else:
        return None
    return "down" if not clear(up, paths, late, 0) and clear(down, paths, (0, 5), 0) else "up"


def spring_move(state: State, name: str | None) -> str | None:
    """What the springs call for where they come down: across the column x 192 to 207, or along
    the top. None is to go on."""
    x, y, paths = state["mario_x"], state["mario_y"], spring_paths(state)
    if state["mario_on_ladder"]:
        return _spring_climb(x, y, paths)
    if name == "R2" and x >= 171:
        land = x + JUMP
        off = max(land, 196)
        way = _leap(x, 216, 1, 208) + _stroll(land, off, 208) + _leap(off, 208, 1, 200)
        return None if clear(way, paths, (0, 5, 10), 1) else "noop"
    if name == "R3":
        off = min(max(x, 195), 207)
        way = _stroll(x, off, 208) + _leap(off, 208, 1, 200) + _stroll(off + JUMP, 220, 200)
        return None if clear(way, paths, (0, 5), 1) else _dodge(x, y, name, paths)
    if (name == "R4" and x < 218) or (name == "R7" and x < 219):
        return "right"
    if name == "R5" and x <= 232:
        land = x - JUMP
        way = _leap(x, 176, -1, 168) + _stroll(land, 203, 168) + _climb(203, 168, 136)
        way += _stroll(203, 217, 136)
        return None if clear(way, paths, (0, 5, 10), 1) else "noop"
    if name == "R6":
        way = _stroll(x, 203, 168) + _climb(203, 168, 136) + _stroll(203, 217, 136)
        return None if clear(way, paths, (0, 5, 10), 0) else _walk_to(x, 213, 1)
    if name == "R8" and x <= 232:
        way = _leap(x, 96, -1, 104) + _leap(x - JUMP, 104, -1, 112)
        return None if clear(way, paths, (0, 5, 10), 1) else "noop"
    if name == "R9":
        off = min(max(x, 199), 214)
        way = _stroll(x, off, 104) + _leap(off, 104, -1, 112)
        return None if clear(way, paths, (0, 5), 1) else _dodge(x, y, name, paths)
    if name == "T":
        way = _stroll(x, 147, 80) + _climb(147, 80, 48)
        if clear(way, paths, (0, 5, 10), 0):
            return None
        return _walk_to(x, 176, 1) if x > 160 else _dodge(x, y, name, paths)
    return None


def fire_move(state: State, before: State | None, name: str | None) -> str | None:
    """The move a fireball calls for, or None. They go down a ladder only when Mario is lower,
    and jumping over one takes 21 px of ledge on its far side."""
    x, y = state["mario_x"], state["mario_y"]
    if state["mario_on_ladder"]:
        near = any(abs(fx - x) <= 14 and 0 < y - fy <= 30 for fx, fy in fireballs(state))
        return "down" if near else None
    if name is None:
        return None
    _, low, high = LEDGES[name]
    for status, fire_x, fire_y in FIREBALLS:
        if not state[status]:
            continue
        fx, fy = state[fire_x], state[fire_y]
        away = fx - x
        if abs(fy - y) <= 8 and abs(away) <= 34 and low - 8 <= fx <= high + 8:
            side = 1 if away >= 0 else -1
            coming = before is not None and side * (fx - before[fire_x]) <= -COMING
            if coming and 14 <= abs(away) <= 25 and low + 1 <= x + side * JUMP <= high - 1:
                return "jump_right" if side > 0 else "jump_left"
            if name == "R8" and 222 <= x <= 232:
                return "jump_left"
            room = x - low if side > 0 else high - x
            if room > 8 and abs(away) <= 30:
                return "left" if side > 0 else "right"
            return "noop"
        if fx > 190:
            if name == "R5" and (fy > 137 or (fy > 100 and fx < 222)):
                return "noop"
            if name == "R6" and (136 < fy < 160 or (fy >= 126 and fx < 219)):
                return _walk_to(x, 213, 1)
            if name == "R7" and fy < 128:
                return _walk_to(x, 217, 1)
    return None


# Pixels a step of a fireball walking fast.
COMING = 2

# Heights from which a jump off the down lift reaches B1, by x: this high or higher.
TO_B1 = {119: 117, 120: 120, 121: 122, 122: 124, 123: 126, 124: 127, 125: 128, 126: 129}
TO_B1 |= {127: 130, 128: 130, 129: 131}
# The same for B2, below it: from the first height to the second. Outside of these he falls to
# his death, so they leave out the first two heights, where he lands a pixel short.
TO_B2 = {124: (139, 143), 125: (141, 146), 126: (142, 149), 127: (143, 151), 128: (143, 154)}
TO_B2 |= {129: (144, 156)}


def _lift_move(x: int, y: int) -> str:
    if x < 87:
        if x < 54:
            return "right"
        if 115 <= y <= 136 - max(0, x - 60):
            return "jump_right"
        return "left" if x > 65 else "noop"
    if y <= TO_B1.get(x, 0):
        return "jump_right"
    first, last = TO_B2.get(x, (0, 0))
    if first <= y <= last:
        return "jump_right"
    if y <= 150 and x < 124:
        return "right"
    if x > 128:
        return "left"
    return "jump_right" if 212 <= y <= 221 else "noop"  # to R1, at the foot of the stairs


def next_move(state: State, before: State | None, *, late: int = 0, mind_fire: bool = True) -> str:
    """The move of the plain way up. Every 3 of `late` have him jump to the down lift from 1 px
    lower, for a better chance of the ledge B1."""
    x, y = state["mario_x"], state["mario_y"]
    if state["mario_jumping"]:
        # Over to the down lift, hold right: every pixel it sinks before he leaves it counts.
        return "right" if 100 <= x <= 128 and 100 <= y <= 135 else "noop"
    climbing, riding = state["mario_on_ladder"], state["mario_on_lift"]
    name = None if climbing or riding else ledge_at(x, y)
    move = fire_move(state, before, name) if mind_fire else None
    if move is None and x >= 140 and not riding:
        move = spring_move(state, name)
    if move:
        return move
    if climbing:
        ladder = ladder_at(x, y)
        return "down" if ladder and ladder[2] == "A2" else "up"
    if riding:
        return _lift_move(x, y)
    if name is None:
        return "noop"
    if name == "A1":
        if x < 30:
            return "right"
        # A lift up to 28 px above his feet is in the way: he hits it or lands under it.
        blocked = any(-28 <= at - y <= -1 for at in lift_heights(state, UP_X))
        return "noop" if blocked else "jump_right"
    if name == "C1":
        if not 93 <= x <= 97:
            return "right" if x < 93 else "left"
        # Jumping 27 px under it at x 94 reaches the ledge at y 120 about half the time and
        # kills him about one time in four; from 23 px he always got on, to ride down to R1.
        high = -23 - late // 3 + max(0, x - 94)
        ready = any(high <= at - y <= -14 for at in lift_heights(state, DOWN_X))
        return "jump_right" if ready else "noop"
    if name in JUMPS:
        side, low, high, _ = JUMPS[name]
        if low <= x <= high:
            return "jump_" + side
        return "right" if x < low else "left"
    if name == "A2":
        way, ladders = "down", [35]
    else:
        way, ladders = "up", [at for at, foot, _ in LADDERS if foot == name]
    if not ladders:
        return "left"
    at = min(ladders, key=lambda ladder: abs(ladder - x))
    # A ladder takes hold from 3 px left of its middle to 4 px right.
    if -2 <= x - at <= 3:
        return way
    return "right" if x < at else "left"


# Room, in pixels, that a step toward an open end needs. A lift is so narrow that he falls off
# if the step sticks twice.
LEDGE_ROOM, LIFT_ROOM = 7, 6


def guard(move: str, state: State, last: str) -> str:
    """The move, unless it walks off a ledge or a lift. A jump button still held is let go
    first, as the game jumps when it goes down."""
    if state["mario_on_ladder"] or state["mario_jumping"]:
        return move
    x, y = state["mario_x"], state["mario_y"]
    if move in ("left", "right"):
        sign = 1 if move == "right" else -1
        if state["mario_on_lift"]:
            middle = UP_X if x < 87 else DOWN_X
            return "noop" if LIFT_REACH - sign * (x - middle) < LIFT_ROOM else move
        name = ledge_at(x, y)
        if name and (name, sign) not in WALLS:
            _, low, high = LEDGES[name]
            if (high - x if sign > 0 else x - low) < LEDGE_ROOM:
                return "noop"
    return "noop" if move.startswith("jump") and last.startswith("jump") else move


def plain_walk(state: State, before: State | None, last: str) -> str:
    """The plain way with the guard rules and no search."""
    return guard(next_move(state, before), state, last)
