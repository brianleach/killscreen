"""Where the snapjaws of Donkey Kong Jr.'s jungle may go in the next seconds, with odds.

Which way one turns at a vine is luck, so each has several ways ahead, and each way a weight. The
odds, speeds and turning points were measured on level 1, from recorded games.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from killscreen.dkongjr_vines import State

LOOK, SLICE = 160, 4  # frames ahead, and frames between two looks
TIMES = LOOK // SLICE + 1
MOST = 64  # ways followed in all
LEAST = 0.02  # a way less likely than this is given up

LEFT, RIGHT, DOWN, UP = 0, 1, 4, 8

# Red snapjaws. The y they walk a floor at: its ends, and the vines they take from it.
WALKS = {
    72: (144, 207, (163, 187)),
    112: (48, 79, (67,)),
    136: (192, 239, (211, 235)),
    160: (48, 95, (67,)),
}
# The y at which a climb or a slide on a vine stops.
STOPS = {67: (112, 160, 216), 163: (72, 192), 187: (72, 176), 211: (40, 136, 192)}
STOPS[235] = STOPS[211]
# How often one takes a vine it walks over to the left or right. It goes down only if Junior is
# below it and up only if he is above.
TAKES = {
    (72, 163): (0.1, 0.37),
    (72, 187): (0.36, 0.21),
    (112, 67): (0.28, 0.31),
    (136, 211): (0.1, 0.38),
    (136, 235): (0.4, 0.25),
    (160, 67): (0.35, 0.37),
}
LEVEL = 8  # pixels up or down within which he counts as neither
SLOW, FAST, RISE = (0.31, 0.45), (0.625, 0.92), (0.215, 0.31)  # pixels a frame; from FASTER on
FASTER = 3  # difficulty
STRAY = 0.05  # how often one turns round on the way between two marks of a floor

# Mario's snapjaws. They start at HAND and go along the top and down one vine.
HAND = (88, 64)
PACE = 1.06  # pixels a frame: each has its own, from 1 to 1.125
STEP_X = 151  # where the top floor goes down by 8 pixels
GO_RIGHT = 0.74
# How often one takes a vine while Junior is below. The last vine on each side it always takes.
DROPS = {
    RIGHT: ((107, 0.38), (139, 0.19), (163, 0.15), (187, 0.15), (211, 1.0)),
    LEFT: ((43, 0.42), (19, 1.0)),
}
OVER = 0.85  # the same with Junior on that vine
GONE = 246
GAPS = (136, 148, 164)  # frames between two of them, in equal shares

Track = tuple[float, np.ndarray]  # weight, and x and y at each look


def _lay(points: list[tuple[float, float, float]]) -> np.ndarray:
    """x and y at each look, from corners (frame, x, y)."""
    frames, x, y = zip(*points, strict=True)
    looks = np.arange(TIMES) * SLICE
    return np.stack([np.interp(looks, frames, x), np.interp(looks, frames, y)])


def _red(state: State, slot: int) -> Iterator[Track]:
    x, y, way = (state[f"snapjaw_{slot}_{part}"] for part in ("x", "y", "dir"))
    faster = state["difficulty"] >= FASTER
    fast, rise, slow = FAST[faster], RISE[faster], SLOW[faster]
    junior = state["junior_y"]
    walk = slow if way == 0 else fast
    if way not in (DOWN, UP):
        way = RIGHT if way == RIGHT else LEFT
    ways = [(1.0, 0.0, float(x), float(y), way, walk, [(0.0, float(x), float(y))])]
    while ways:
        weight, frame, x, y, way, walk, corners = ways.pop()
        if frame >= LOOK or len(corners) > 20:
            yield weight, _lay(corners)
            continue
        if way in (DOWN, UP):
            stops = STOPS.get(round(x))
            ahead = [s for s in stops or () if (s > y if way == DOWN else s < y)]
            if not ahead:
                if stops is None:
                    yield weight, _lay([*corners, (LOOK, x, y)])
                else:
                    ways.append((weight, frame, x, y, UP if way == DOWN else DOWN, walk, corners))
                continue
            stop = min(ahead) if way == DOWN else max(ahead)
            frame += abs(stop - y) / (fast if way == DOWN else rise)
            corners = [*corners, (frame, x, stop)]
            if stop in WALKS:
                way = LEFT if stop == 136 else RIGHT
            else:
                way = UP if way == DOWN else DOWN
            ways.append((weight, frame, x, stop, way, fast, corners))
            continue
        if round(y) not in WALKS:
            yield weight, _lay([*corners, (LOOK, x, y)])
            continue
        left, right, vines = WALKS[round(y)]
        end = right if way == RIGHT else left
        ahead = [v for v in vines if (x < v if way == RIGHT else x > v)]
        mark = (min(ahead) if way == RIGHT else max(ahead)) if ahead else end
        then = frame + abs(mark - x) / walk
        back = LEFT if way == RIGHT else RIGHT
        if weight * STRAY >= LEAST and abs(mark - x) > 8:
            half = (frame + then) / 2, (x + mark) / 2, y
            ways.append((weight * STRAY, *half, back, fast, [*corners, half]))
            weight *= 1 - STRAY
        corners = [*corners, (then, mark, y)]
        if not ahead:
            ways.append((weight, then, mark, y, back, fast, corners))
            continue
        # Junior's height now stands for his height then.
        climbs = DOWN if junior > y + LEVEL else UP if junior < y - LEVEL else None
        if climbs == UP and y in (72, 112):
            climbs = None
        takes = TAKES[round(y), mark][way == RIGHT] if climbs else 0.0
        if takes and weight * takes >= LEAST:
            ways.append((weight * takes, then, mark, y, climbs, fast, corners))
            weight *= 1 - takes
        beyond = mark + (0.5 if way == RIGHT else -0.5)
        ways.append((weight, then, beyond, y, way, walk, corners))


def _top_y(x: float) -> int:
    return HAND[1] if x < STEP_X else HAND[1] + 8


def _mario(state: State, x: float, y: float, way: int, start: float) -> Iterator[Track]:
    """The ways of one that is at x, y from frame `start` on. Before that it is not there."""
    corners = [(0.0, 0.0, 0.0), (start - 0.01, 0.0, 0.0)] if start else []
    corners.append((start, x, y))
    if y > HAND[1] + 8:
        end = start + (GONE - y) / PACE
        yield 1.0, _lay([*corners, (end, x, GONE), (end + 1, 0, 0)])
        return
    below = state["junior_y"] > y + LEVEL
    weight, frame = 1.0, start
    for vine, odds in DROPS[way]:
        if vine < x if way == RIGHT else vine > x:
            continue
        if y < _top_y(vine):
            x, before = max(x, STEP_X), x
            frame += (x - before) / PACE
            corners.append((frame, x, y))
            frame += (_top_y(vine) - y) / PACE
            y = _top_y(vine)
            corners.append((frame, x, y))
        frame += abs(vine - x) / PACE
        x = vine
        corners.append((frame, x, y))
        if odds < 1.0:
            odds = 0.0 if not below else OVER if abs(state["junior_x"] - vine) <= 2 else odds
        if odds:
            end = frame + (GONE - y) / PACE
            yield weight * odds, _lay([*corners, (end, x, GONE), (end + 1, 0, 0)])
        weight *= 1 - odds


def _age(x: int, y: int) -> float:
    """Frames since one of Mario's left his hand."""
    return (abs(x - HAND[0]) + y - HAND[1]) / PACE


def forecast(state: State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The likeliest ways of all snapjaws, up to MOST: their weights, whether they are Mario's,
    and x and y at each look (ways, 2, TIMES)."""
    red = [t for i in range(5) if state[f"snapjaw_{i}_active"] for t in _red(state, i)]
    his, ages = [], []
    for i in range(10):
        x, y = state[f"release_{i}_x"], state[f"release_{i}_y"]
        if not state[f"release_{i}_active"] or not x:
            continue
        his += _mario(state, x, y, RIGHT if x >= HAND[0] else LEFT, 0.0)
        ages.append(_age(x, y))
    # The next one does not show yet, but they come at regular times.
    for gap in GAPS if ages else ():
        start = max(gap - min(ages), SLICE)
        if start < LOOK:
            for way, share in ((RIGHT, GO_RIGHT), (LEFT, 1 - GO_RIGHT)):
                for weight, track in _mario(state, *HAND, way, start):
                    his.append((weight * share / len(GAPS), track))
    ways = [(w, False, t) for w, t in red] + [(w, True, t) for w, t in his]
    ways = sorted(ways, key=lambda way: -way[0])[:MOST]
    if not ways:
        return np.zeros(0), np.zeros(0, bool), np.zeros((0, 2, TIMES))
    weights, marios, tracks = zip(*ways, strict=True)
    return np.array(weights), np.array(marios), np.stack(tracks)
