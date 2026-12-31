"""Play Donkey Kong Jr.'s electric screen by rules, weighing whole moves against the sparks.

The five sparks that keep to a beam follow fixed rectangles. The three blue sparks drop from the
top beam through one of four gaps: at the first three gaps they take the gap with even odds, and
at the last one they must. The random number is not looked at.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_electric_route import electric
from killscreen.dkongjr_rules import LOOK, SLICE, TIMES, Forecast, Rules
from killscreen.dkongjr_vines import State

SPARKS = 10  # release slots used by this screen
# Each spark that keeps to a beam: its slot, beam top and bottom.
BEAMS = {
    0: (71, 88),
    1: (127, 144),
    2: (207, 224),
    3: (167, 184),
    7: (167, 184),
}
X_LEFT, X_RIGHT = 55, 200
# The gaps a blue spark may drop through from the top beam, left to right.
DROPS = (179, 147, 99, 67)
# How far a spark's middle is from Junior's when they touch: left, right, up and down, by where
# his body is (neither, on the right of a vine, between two vines, on the left).
REACH = np.array(
    [
        (11, 11, 10, 10),
        (7, 17, 12, 10),
        (13, 11, 10, 12),
        (17, 7, 12, 10),
    ]
)


def _rect_step(x: int, y: int, d: int, top: int, bottom: int, speed: int) -> tuple[int, int, int]:
    """One frame of a spark keeping to the rectangle top..bottom, left..right."""
    if d == 4:
        x -= speed
        if x <= X_LEFT:
            return x, y, 32 if y <= (top + bottom) // 2 else 16
    elif d == 2:
        x += speed
        if x >= X_RIGHT:
            return x, y, 32 if y <= (top + bottom) // 2 else 16
    elif d == 32:
        y += 1
        if y >= bottom:
            return x, y, 2 if x <= X_LEFT else 4
    elif d == 16:
        y -= 1
        if y <= top:
            return x, y, 2 if x <= X_LEFT else 4
    return x, y, d


def _blue_step(x: int, y: int, d: int) -> list[tuple[float, int, int, int]]:
    """One frame of a blue spark, with the odds of each way it may go."""
    if d == 4:
        if y == 88:
            if x - 1 <= DROPS[-1]:
                return [(1.0, DROPS[-1], y, 1)]
            if x - 1 in DROPS[:-1]:
                col = x - 1
                return [(0.5, col, y, 1), (0.5, col, y, 4)]
            return [(1.0, x - 1, y, 4)]
        if y == 184 and x - 1 <= 187:
            return [(1.0, min(x - 1, 187), y, 1)]
        if y in (126, 206) and x - 1 <= X_LEFT:
            return [(1.0, X_LEFT, y, 32)]
        return [(1.0, x - 1, y, 4)]
    if d == 2:
        if y == 71 and x + 1 >= X_RIGHT:
            return [(1.0, X_RIGHT, y, 32)]
        if y in (144, 224) and x + 1 >= 67:
            return [(1.0, 67, y, 1)]
        if y in (166, 167) and x + 1 >= X_RIGHT:
            return [(1.0, X_RIGHT, y, 32)]
        if y == 246 and x + 1 >= 72:
            return [(1.0, 72, y, 32)]
        return [(1.0, x + 1, y, 2)]
    if d == 1:
        if x in DROPS and 88 <= y <= 126:
            target, turn = 126, 4
        elif x == 67 and 144 <= y <= 166:
            target, turn = 166, 2
        elif x == 187 and 184 <= y <= 206:
            target, turn = 206, 4
        elif x == 67 and 224 <= y <= 246:
            target, turn = 246, 2
        else:
            return [(1.0, x, min(y + 1, 250), 32)]
        if y >= target:
            return [(1.0, x, y, turn)]
        if y + 1 >= target:
            return [(1.0, x, target, 1)]
        return [(1.0, x, y + 1, 1)]
    if d == 32:
        if y >= 246:
            return [(1.0, x, y + 1, 32)]
        if x == X_RIGHT and y < 88:
            return [(1.0, x, y + 1, 4 if y + 1 >= 88 else 32)]
        if x == X_LEFT and 126 <= y < 144:
            return [(1.0, x, y + 1, 2 if y + 1 >= 144 else 32)]
        if x == X_RIGHT and 166 <= y < 184:
            return [(1.0, x, y + 1, 4 if y + 1 >= 184 else 32)]
        if x == X_LEFT and 206 <= y < 224:
            return [(1.0, x, y + 1, 2 if y + 1 >= 224 else 32)]
        return [(1.0, x, y + 1, 32)]
    return [(1.0, x, y, d)]


def _blue_paths(x: int, y: int, d: int) -> list[tuple[float, np.ndarray]]:
    """Every way a blue spark may go, with odds and x, y at each look."""
    branches = [(1.0, x, y, d, [(x, y)])]
    for _ in range(LOOK):
        nxt = []
        for o, bx, by, bd, path in branches:
            if by >= 250:
                nxt.append((o, bx, by, bd, path + [(-99, -99)]))
                continue
            for oo, nx, ny, nd in _blue_step(bx, by, bd):
                if ny >= 250:
                    nxt.append((o * oo, nx, ny, nd, path + [(-99, -99)]))
                else:
                    nxt.append((o * oo, nx, ny, nd, path + [(nx, ny)]))
        branches = nxt
    out = []
    for o, _, _, _, path in branches:
        pts = np.array(path, dtype=np.float32)
        out.append((o, pts[::SLICE].T))
    return out


def forecast(state: State) -> Forecast:
    """The ways of the sparks, with odds, reach and x and y at each look."""
    level = state["level"]
    odds, tracks = [], []
    for slot in range(SPARKS):
        if not state[f"release_{slot}_active"] or state[f"release_{slot}_blue"]:
            continue
        x, y, d = (state[f"release_{slot}_{p}"] for p in ("x", "y", "dir"))
        top, bottom = BEAMS[slot]
        speed = 2 if slot == 0 or (slot == 1 and level > 3) else 1
        xs, ys = [], []
        for frame in range(LOOK + 1):
            if frame % SLICE == 0:
                xs.append(x)
                ys.append(y)
            if frame < LOOK:
                x, y, d = _rect_step(x, y, d, top, bottom, speed)
        odds.append(1.0)
        tracks.append(np.array([xs, ys], dtype=np.float32))
    for slot in range(SPARKS):
        if not state[f"release_{slot}_active"] or not state[f"release_{slot}_blue"]:
            continue
        x, y, d = (state[f"release_{slot}_{p}"] for p in ("x", "y", "dir"))
        for o, track in _blue_paths(x, y, d):
            odds.append(o)
            tracks.append(track)
    if not odds:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros((0, 4, 4), dtype=np.float32),
            np.zeros((0, 2, TIMES), dtype=np.float32),
        )
    return (
        np.array(odds, dtype=np.float32),
        np.repeat(REACH[None], len(odds), axis=0).astype(np.float32),
        np.stack(tracks).astype(np.float32),
    )


ELECTRIC_RULES = Rules(
    electric,
    forecast,
    (
        "level",
        *(
            f"release_{i}_{part}"
            for i in range(SPARKS)
            for part in ("active", "x", "y", "dir", "blue")
        ),
    ),
)
worths, open_worths, rules_way = ELECTRIC_RULES.worths, ELECTRIC_RULES.open_worths, ELECTRIC_RULES.way
