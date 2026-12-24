"""Frogger's board on paper: lanes, bays, hit rules and hops, and where all of it will be.

The lanes, dives and bays follow fixed rules, so a forecast from one state holds until the game
changes the lane speeds, a snake or an otter comes, or a new level starts. Everything here was
read out of the game's code and put in other words, or measured in play; no table of the game's
is copied. A frame is one of the game's, 60 a second.

The frog's place is (x, y) as in RAM. A row is y // 16: 14 the start strip, 13 to 9 the road,
8 the middle strip, 7 to 3 the river, 2 the home bays.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

State = dict[str, int]

START, STRIP, TOP, HOME = 14, 8, 3, 2
RIVER, ROAD = range(TOP, STRIP), range(STRIP + 1, START)
# Pixels a frame of a hop, the frames that move, the first of them, and the frames in all.
STRIDE, MOVING, FIRST, HOP = 2, 8, 2, 10
# Hops held up under a filled bay are followed for this many more steps of 5 frames.
LATE = 2
HOPS = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
# He does not hop left from x below this, nor right from the other on.
LEFT_LIMIT, RIGHT_LIMIT = 0x20, 0xE0
# On the river he dies when carried to x below the first or not below the second.
LEFT_EDGE, RIGHT_EDGE = 0x08, 0xE7
BAYS = 5
BAY_X, BAY_APART, BAY_WIDTH = 0x15, 48, 8
# Below this y a frog on the way up is in a bay or dead.
IN_BAY = 0x2A
# The bay crocodile's snout comes at frame 0 of the bay clock; it bites from the first of these
# frames until the second. A fly leaves at the third.
CROC_BITES, CROC_LEAVES, FLY_LEAVES = 80, 176, 112
UNIT = 32  # frames in a unit of time


class Lane(NamedTuple):
    name: str
    row: int
    way: int  # 1 right, -1 left
    width: int
    most: int  # places in its list


LANES = (
    Lane("log_top", 3, 1, 60, 3),
    Lane("pairs", 4, -1, 31, 5),
    Lane("log_long", 5, 1, 92, 2),
    Lane("log_short", 6, 1, 44, 3),
    Lane("threes", 7, -1, 47, 4),
    Lane("truck", 9, -1, 34, 4),
    Lane("racer", 10, 1, 18, 4),
    Lane("sedan", 11, -1, 18, 5),
    Lane("tractor", 12, 1, 18, 4),
    Lane("car", 13, -1, 18, 5),
)
LANE_AT = {lane.row: lane for lane in LANES}
LANE_ROWS = np.array([lane.row for lane in LANES])
ON_RIVER = np.array([lane.row in RIVER for lane in LANES])
# An object covers frog x from `x - reach - width + 1` to `x - reach`.
RIVER_REACH, ROAD_REACH = 12, 3
# A snake moves every 4 frames, from level 6 every 8: 2 pixels on the strip, 1 along a long log,
# where it turns this far short of the log's x. While it faces left and the log's far end is off
# the screen, at least this far round, it lies still.
# An otter swims 1 pixel along its gap every 8 frames, and goes at the gap's end: at the x of the
# object behind it, or this far beyond the width of the next.
SNAKE_STEP, SNAKE_TURNS, SNAKE_WAITS = 2, (15, 80), 170
OTTER_BEAT, OTTER_GOES = 8, 19
SNAKE_ON_STRIP, SNAKE_LEAVES = 0x7E, 240
GONE = -1000
# A snake or otter no further than this from its forecast is where it should be.
NEARLY = 3
# The turtles' dive clocks: steps a frame, and the clock values between which they are under.
DIVES = {"pairs": (1, 160, 176), "threes": (2, 80, 96)}


def row_of(state: State) -> int:
    return state["frog_y"] >> 4


def frames_left(state: State) -> int:
    """Frames until the frog runs out of time."""
    return state["time_left"] * UNIT + state["timer_frames"]


def objects(state: State, lane: Lane) -> list[int]:
    count = min(state[f"{lane.name}_count"], lane.most)
    return [state[f"{lane.name}_{i}_x"] for i in range(count)]


def speed(state: State, lane: Lane) -> float:
    """Pixels a frame, to the right."""
    rate, slow = state[f"lane_{lane.row - TOP}_rate"], state[f"lane_{lane.row - TOP}_slow"]
    return lane.way * (1 / max(rate, 1) if slow else rate)


def under(state: State, lane: Lane, frames: int = 0) -> bool:
    """Whether a turtle lane's last group is under water then."""
    steps, first, last = DIVES[lane.name]
    return first <= (state[f"{lane.name}_clock"] + steps * frames) % 256 < last


def bay_at(x: int) -> int | None:
    """The bay a frog at x would hop up into."""
    bay, off = divmod(x - BAY_X, BAY_APART)
    return bay if 0 <= bay < BAYS and off < BAY_WIDTH else None


def cause_of_death(state: State) -> str:
    """What killed the frog, from a state in which it is dying."""
    x, row = state["frog_x"], state["frog_y"] >> 4
    if state["time_left"] == 0 and not state["drowned"]:
        return "time"
    if state["frog_y"] < IN_BAY:
        bay = bay_at(x)
        return "bank" if bay is None or state["bay_crocodile"] != bay + 1 else "bay crocodile"
    if row > STRIP:
        return "traffic"
    for name, least, most in (("snake_0", 0, 16), ("snake_1", 0, 16), ("otter", 4, 21)):
        way = 1 if name == "otter" else -1
        flag = state["otter_left" if name == "otter" else f"{name}_right"] > 0
        ahead = (state[f"{name}_x"] - x) * way * (1 if flag else -1)
        near = least <= ahead <= most and state["frog_y"] & ~15 == (state[f"{name}_y"] + 2) & ~15
        if state[f"{name}_state"] and near:
            return name.split("_")[0]
    if row in RIVER and not LEFT_EDGE <= x < RIGHT_EDGE:
        return "carried off"
    if row == TOP and state["river_crocodile"] and 0 <= state["log_top_0_x"] - x < 40:
        return "river crocodile"
    return "water"


def shifts(state: State, lane: Lane, frames: int) -> np.ndarray:
    """How far right the lane has moved after 0 to `frames` frames."""
    index = lane.row - TOP
    rate, slow = state[f"lane_{index}_rate"], state[f"lane_{index}_slow"]
    wait = state[f"lane_{index}_wait"]
    moves = np.zeros(frames + 1, dtype=np.int64)
    if slow:
        moves[wait or rate :: max(rate, 1)] = 1
    else:
        moves[wait + 1 :] = rate
        if 0 < wait <= frames:
            moves[wait] = 1
    moves[0] = 0
    return lane.way * np.cumsum(moves)


class Creatures:
    """The snakes and the otter on the board now, for `frames` frames after a state."""

    def __init__(self, state: State, shift: dict[int, np.ndarray], frames: int) -> None:
        """`shift` says how far each row's lane has moved after each frame."""
        self.state, self.shift, self.frames = state, shift, frames
        # bitten[t, row, x]: one of them gets a frog resting there.
        self.bitten = np.zeros((frames + 1, 16, 256), dtype=bool)
        # Each one's x at every frame, or GONE, and whether it faces right.
        self.creatures: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for slot in (0, 1):
            if state[f"snake_{slot}_state"]:
                self._snake(slot)
        if state["otter_state"]:
            self._otter()

    def _bite(self, row: int, first: np.ndarray, last: np.ndarray) -> None:
        """From frame 1 on, the row is not for a frog with x from `first` to `last`."""
        xs = np.arange(256)
        self.bitten[1 : len(first) + 1, row] |= (xs >= first[:, None]) & (xs <= last[:, None])

    def _snake(self, slot: int) -> None:
        state, times = self.state, np.arange(self.frames + 1)
        x, right = state[f"snake_{slot}_x"], bool(state[f"snake_{slot}_right"])
        # Which frame of the beat it is on is not known, so it may be one move further.
        pause = 4 if state["level"] < 6 else 8
        least, most = times // pause, (times + pause - 1) // pause
        if state[f"snake_{slot}_y"] == SNAKE_ON_STRIP:
            way = SNAKE_STEP if right else -SNAKE_STEP
            row, places = STRIP, [x + way * least, x + way * most]
            faces = [np.full(len(times), right)] * 2
        else:
            row = LANES[2].row
            short = min(((log - x) % 256 for log in objects(state, LANES[2])), default=0)
            log = x + short + self.shift[row]
            shorts, ways = [], []
            for beat in range(most[-1] + 1):
                shorts.append(short)
                ways.append(right)
                if short <= SNAKE_TURNS[0] if right else short >= SNAKE_TURNS[1]:
                    right = not right
                elif right:
                    short -= 1
                else:
                    end = log[min(beat * pause, self.frames)] - SNAKE_TURNS[1]
                    short += end % 256 < SNAKE_WAITS
            places = [log - np.array(shorts)[beats] for beats in (least, most)]
            faces = [np.array(ways)[beats] for beats in (least, most)]
        # It goes at the screen's edge: at x 256 facing right, at 240 facing left. One that turned
        # beyond its own edge comes round once more.
        ends = np.where(faces[0], places[0] // 256, (places[0] - SNAKE_LEAVES) // -256)
        gone = np.maximum.accumulate((ends != ends[0]) & (faces[0] == faces[0][0]))
        self.creatures[f"snake_{slot}"] = np.where(gone, GONE, places[0] % 256), faces[0]
        for place, face in zip(places, faces, strict=True):
            at = np.where(gone, GONE, place % 256)
            first, last = np.where(face, at, at - 17), np.where(face, at + 18, at + 1)
            if row != STRIP:
                # Just where it turns varies by a few pixels.
                short = log - place
                turns = (short <= SNAKE_TURNS[0] + 4) | (short >= SNAKE_TURNS[1] - 3)
                first = np.where(turns, at - 17, first - 2)
                last = np.where(turns, at + 18, last + 2)
            self._bite(row, first[1:], last[1:])

    def _otter(self) -> None:
        state, times = self.state, np.arange(self.frames + 1)
        x, left = state["otter_x"], bool(state["otter_left"])
        lane = LANE_AT.get(state["otter_y"] >> 4)
        if lane is None or lane.row not in RIVER:
            return
        there = objects(state, lane)
        if left:
            most = min(((x - v) % 256 for v in there), default=0)
        else:
            most = min(((v - x) % 256 for v in there), default=0) - lane.width - OTTER_GOES
        moves = times // OTTER_BEAT
        place = (x + self.shift[lane.row] + (-moves if left else moves)) % 256
        place = np.where(moves > max(most, 0) + 1, GONE, place)
        self.creatures["otter"] = place, np.full(len(times), not left)
        front = place + np.where(left, -4, 22)
        self._bite(lane.row, (front - 17)[1:], front[1:])

    def creatures_match(self, state: State, frame: int) -> bool:
        """Whether the snakes and the otter are where they were forecast, or gone as they were."""
        for name, right in (("snake_0", "right"), ("snake_1", "right"), ("otter", "left")):
            place, faces = self.creatures.get(name, (None, None))
            forecast = place is not None and place[frame] != GONE
            if not state[f"{name}_state"]:
                if forecast:
                    return False
                continue
            if not forecast or abs(state[f"{name}_x"] - int(place[frame])) > NEARLY:
                return False
            if (state[f"{name}_{right}"] > 0) != (faces[frame] == (right == "right")):
                return False
        return True


class Forecast(Creatures):
    """The board for `frames` frames after a state. Frame 1 is the next one."""

    def __init__(self, state: State, frames: int) -> None:
        super().__init__(state, {lane.row: shifts(state, lane, frames) for lane in LANES}, frames)
        self.drift = np.zeros((frames + 1, 16), dtype=np.int64)
        # safe[t, row, x]: no car hits, or something carries, a frog there in frame t. The game
        # checks twice; on the road the second check, for a frog between two rows, reaches further.
        self.safe = np.ones((frames + 1, 17, 256), dtype=bool)
        self.safe_between = np.ones((frames + 1, 17, 256), dtype=bool)
        shift = np.stack([self.shift[lane.row] for lane in LANES], axis=1)
        self.drift[1:, LANE_ROWS] = shift[1:] - shift[:-1]
        # Each lane as it is now, whole and without its last group, which may be under water.
        covered = np.zeros((len(LANES), 2, 256), dtype=bool)
        down = np.zeros(shift.shape, dtype=np.int64)
        for i, lane in enumerate(LANES):
            there = objects(state, lane)
            covered[i, 0] = _covered(there, lane.width)
            if lane.name in DIVES:
                covered[i, 1] = _covered(there[:-1], lane.width)
                steps, first, last = DIVES[lane.name]
                clock = (state[f"{lane.name}_clock"] + steps * np.arange(frames + 1)) % 256
                down[:, i] = (clock >= first) & (clock < last)
        # The frog is checked against the lane before it moves in that frame.
        before = np.zeros_like(shift)
        before[1:] = shift[:-1]
        turned, lanes = turns(covered), np.arange(len(LANES))
        for table, road_reach in ((self.safe, ROAD_REACH), (self.safe_between, RIVER_REACH)):
            reach = np.where(ON_RIVER, RIVER_REACH, road_reach)
            table[:, LANE_ROWS] = turned[lanes, down, (reach - before) % 256] ^ ~ON_RIVER[:, None]
        self._river_crocodile()

    def _river_crocodile(self) -> None:
        """Frames when the first top log has a mouth, and the x a frog must not have then."""
        state = self.state
        nose = (state["log_top_0_x"] + np.concatenate(([0], self.shift[TOP][:-1]))) % 256
        passes = np.cumsum((nose == 0) & (np.concatenate(([1], nose[:-1])) != 0))
        level = state["level"]
        if level < 2:
            there = np.zeros(self.frames + 1, dtype=bool)
        elif level < 5:
            there = (state["river_crocodile"] + passes) % 2 == 1
        else:
            there = (state["river_crocodile"] > 0) | (passes > 0)
        away = nose[:, None] - np.arange(256)
        self.crocodile = there
        self.mouth = there[:, None] & (away >= 0) & (away < 40) & (nose[:, None] >= 32)

    def objects(self, lane: Lane, frame: int) -> list[int]:
        """Where the lane's objects are after `frame` frames."""
        return [int(x + self.shift[lane.row][frame]) % 256 for x in objects(self.state, lane)]

    def bay_open(self, frame: int, bay: int) -> float:
        return bay_open(self.state, frame, bay)


def bay_open(state: State, frame: int, bay: int) -> float:
    """The chance that a frog who reaches the bay `frame` frames after a state gets home."""
    if state[f"home_{bay}_filled"]:
        return 0.0
    if state["level"] % 2:
        return 1.0
    clock = state["bay_clock"] + frame
    if not CROC_BITES <= clock % 256 < CROC_LEAVES:
        return 1.0
    if clock < 256:
        return float(state["bay_crocodile"] != bay + 1)
    return 1 - 1 / (BAYS + 1)  # the next one's bay, or none, is as good as random


def bays_open(state: State, frames: int) -> np.ndarray:
    """bay_open for every bay and for 0 to `frames` - 1 frames after a state."""
    clock = state["bay_clock"] + np.arange(frames)
    bites = (clock % 256 >= CROC_BITES) & (clock % 256 < CROC_LEAVES) & (state["level"] % 2 == 0)
    now = clock < 256
    chances = np.ones((BAYS, frames))
    for bay in range(BAYS):
        chances[bay, bites & ~now] = 1 - 1 / (BAYS + 1)
        if state["bay_crocodile"] == bay + 1:
            chances[bay, bites & now] = 0
        if state[f"home_{bay}_filled"]:
            chances[bay] = 0
    return chances


def _covered(there: list[int], width: int) -> np.ndarray:
    """For every x, whether an object lies less than `width` right of there."""
    return ((np.array(there, dtype=np.int64)[:, None] - np.arange(256)) % 256 < width).any(axis=0)


def turns(rows: np.ndarray) -> np.ndarray:
    """turns(rows)[..., by, x] is rows[..., (by + x) % 256], for `by` from 0 to 256.

    Taking whole rows from it is much faster than looking up each x.
    """
    twice = np.concatenate([rows, rows], axis=-1)
    return np.lib.stride_tricks.sliding_window_view(twice, 256, axis=-1)


class Frogs:
    """Many frogs at once, moved through a forecast from a frame on.

    `step` plays one frame. A frog leaves `on` when he dies (`dead`) or gets into a bay that is
    not filled (`bay`, else -1, in frame `when`).
    """

    def __init__(
        self, forecast: Forecast, frame: int, x: np.ndarray, y: np.ndarray, move: np.ndarray
    ) -> None:
        """`move` has a (dx, dy) of -1, 0 or 1 for each frog, pressed from the start."""
        self.forecast, self.frame, self.frames = forecast, frame, 0
        self.x, self.y = x.astype(np.int64), y.astype(np.int64)
        self.dx, self.dy = move[:, 0] * STRIDE, move[:, 1] * STRIDE
        self.left = np.zeros(len(x), dtype=np.int64)  # moving frames left of the hop
        self.wants = (move != 0).any(axis=1)
        self.on = np.ones(len(x), dtype=bool)
        self.dead = np.zeros(len(x), dtype=bool)
        self.bay, self.when = np.full(len(x), -1), np.zeros(len(x), dtype=np.int64)
        self.filled = np.array([forecast.state[f"home_{i}_filled"] for i in range(BAYS)]) > 0

    def step(self, pressed: bool) -> None:
        self.frame += 1
        self.frames += 1
        board, t, x, y = self.forecast, self.frame, self.x, self.y
        on = self.on
        dead = board.mouth[t, x & 255] & (y >= 0x22) & (y < 0x33)
        # Up at the bays. Under a filled one the game does not read the stick at all.
        top = y < 0x31
        bay, off = np.divmod(x - BAY_X, BAY_APART)
        under_bay = top & (bay >= 0) & (bay < BAYS) & (off < BAY_WIDTH)
        stuck = under_bay & self.filled.take(bay, mode="clip")
        inside = top & (y < IN_BAY)
        home = inside & under_bay & ~stuck
        dead |= inside & ~under_bay
        if pressed and self.frames >= FIRST:
            starts = self.wants & ~stuck & on
            self.left[starts] = MOVING
            self.wants &= ~starts
        moving = (self.left > 0) & ~stuck & on & ~home
        x = x + self.dx * moving
        y = y + self.dy * moving
        self.left -= moving
        row, part, at = y >> 4, y & 15, x & 255
        live = ~home
        dead |= live & (part < 9) & ~board.safe[t, row, at]
        after = (y + 15) >> 4
        dead |= live & ((part == 0) | (part >= 6)) & ~board.safe_between[t, after, at]
        river = (y >= 0x30) & (y < 0x73)
        carried = np.where(part < 3, row, np.where(part >= 12, row + 1, 0)) * river
        drift = board.drift[t, carried]
        x = x + drift * live
        dead |= live & (drift != 0) & ((x < LEFT_EDGE) | (x >= RIGHT_EDGE))
        dead |= live & (part == 0) & board.bitten[t, row, x & 255]
        self.x, self.y = np.where(on, x, self.x), np.where(on, y, self.y)
        got_in = on & home & ~dead
        self.bay, self.when = np.where(got_in, bay, self.bay), np.where(got_in, t, self.when)
        self.dead |= on & dead
        self.on = on & ~dead & ~home
