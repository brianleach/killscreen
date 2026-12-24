"""The frogger view: the frog, what each hop would do, the lanes around it and the bays.

Like killscreen.dkong_rivet_view it is worked out from one state and the action held last, so
saved states are enough to make it again. Checkpoints and recorded examples depend on the meaning
and order of its values.
"""

from __future__ import annotations

import numpy as np

from killscreen.frogger_route import (
    BAY_APART,
    BAY_WIDTH,
    BAY_X,
    BAYS,
    CROC_BITES,
    CROC_LEAVES,
    DIVES,
    FLY_LEAVES,
    HOME,
    HOP,
    HOPS,
    LANE_AT,
    LANES,
    LATE,
    LEFT_LIMIT,
    RIGHT_LIMIT,
    RIVER,
    RIVER_REACH,
    ROAD,
    ROAD_REACH,
    START,
    TOP,
    Forecast,
    Frogs,
    Lane,
    State,
    objects,
    speed,
)

NAMES = tuple(HOPS)
BEAT = 5  # frames a hop starts late when the action before it sticks
SOON = 64  # frames ahead the hops are judged
FAR = 128  # frames or pixels that count as far off
SEEN = SOON + HOP + (LATE + 1) * BEAT + 1

FROG = 12 + 13
WAITING, HOPPING = 2, 6
ROW, ROWS = 15, 4
DIVER, CREATURE, BAY = 4, 7, 7


def frogger_feature_count() -> int:
    hops = WAITING + len(NAMES) * HOPPING
    return FROG + hops + ROWS * ROW + 2 * DIVER + 3 + 3 * CREATURE + BAYS * BAY + 2 + 3


def _part(value: float, most: float) -> float:
    """`value` as a share of `most`, kept within -1 and 1."""
    return max(-1.0, min(1.0, value / most))


def _offset(a: int, b: int) -> int:
    """How far right of b a is, the shorter way round."""
    return (a - b + 128) % 256 - 128


def in_play(state: State) -> bool:
    """A frog is on the board and alive."""
    return bool(state["in_play"]) and not (state["dying"] or state["frog_home"])


class FroggerView:
    """Zeros while no frog is in play."""

    def observe(self, state: State, held: str) -> np.ndarray:
        row = state["frog_y"] >> 4
        if not in_play(state) or not HOME <= row <= START:
            return np.zeros(frogger_feature_count(), dtype=np.float32)
        lane = LANE_AT.get(row)
        drift = speed(state, lane) if lane and row in RIVER else 0.0
        values = self._frog(state, held, row)
        values += self._hops(state, held)
        for seen in (row, row - 1, row - 2, row + 1):
            values += self._row(state, seen, drift)
        values += self._divers(state) + self._creatures(state, row)
        values += self._bays(state, drift)
        return np.array(values, dtype=np.float32)

    def _frog(self, state: State, held: str, row: int) -> list[float]:
        x = state["frog_x"]
        hopping = max(state[f"hop_{name}"] for name in NAMES)
        return [
            *(float(row == i) for i in range(TOP, START + 1)),
            x / 255,
            _part(_offset(x, LEFT_LIMIT) if x < LEFT_LIMIT + 32 else 32, 32),
            _part(RIGHT_LIMIT - x, 32),
            *(float(held == name) for name in NAMES),
            _part(hopping, 9),
            state["time_left"] / 60,
            _part(state["time_left"], 10),
            state["homes_filled"] / BAYS,
            _part(state["level"], 6),
            _part(state["lives"], 4),
        ]

    def _hops(self, state: State, held: str) -> list[float]:
        """Whether staying put and each hop are safe, by the game's own rules."""
        board = Forecast(state, SEEN)
        x, y = state["frog_x"], state["frog_y"] & ~15
        stay = _stay(board, 0, x, y)
        values = [stay / SOON, float(stay > BEAT)]
        # Four frogs who hop now, then four who first wait a step.
        late = np.repeat([0, BEAT], 4)
        waited = x + (board.shift[y >> 4][late] if y >> 4 in RIVER else late * 0)
        frogs = Frogs(board, late, waited, np.full(8, y), np.tile(list(HOPS.values()), (2, 1)))
        for frame in range(1, HOP + 1):
            frogs.step(frame <= BEAT + 1)
        landings = _landings(frogs)
        for i, name in enumerate(NAMES):
            can = {"left": x >= LEFT_LIMIT, "right": x < RIGHT_LIMIT, "down": y >> 4 < START}
            # A stick held on does nothing only once the game has taken a hop from it: a press
            # under a filled bay is not read, and hops as soon as the frog is carried out.
            spent = name == held and state[f"held_{name}"] > 0
            values.append(float(can.get(name, True) and not spent))
            home = 0.0
            for frog in (i, i + 4):
                length = 0
                if frogs.bay[frog] >= 0:
                    chance = board.bay_open(int(frogs.when[frog]), int(frogs.bay[frog]))
                    length = SOON if chance == 1 else 0
                    home = max(home, chance)
                elif frog in landings and (frog < 4 or stay > BEAT):
                    length = _stay(board, *landings[frog])
                values += [float(length > 0), length / SOON]
            values.append(home)
        return values

    def _row(self, state: State, row: int, drift: float) -> list[float]:
        """A row at the frog's x: what is there, when that changes, and the room each way."""
        lane = LANE_AT.get(row)
        river = row in RIVER
        values = [float(river), float(row in ROAD), float(row == HOME), float(row > START)]
        if lane is None:
            return values + [0.0] * (ROW - len(values))
        good, group, closing = _places(state, lane), None, speed(state, lane) - drift
        x = state["frog_x"]
        # Seen from the lane, the frog moves the other way.
        way = -1 if closing > 0 else 1
        ahead = good[(x + way * np.arange(256)) % 256]
        turns = (np.flatnonzero(ahead[1:] != ahead[:-1]) + 1).tolist()[:3]
        pace = abs(closing)
        times = [t / pace if pace else FAR for t in turns] + [FAR] * (3 - len(turns))
        room = []
        for side in (-1, 1):
            along = good[(x + side * np.arange(256)) % 256]
            ends = np.flatnonzero(along != along[0])
            room.append(int(ends[0]) if len(ends) else 256)
        group = 0.0
        if lane.name in DIVES and lane_count(state, lane):
            diver = _places(state, lane, only_last=True)
            nearest = 0 if ahead[0] else (turns[0] if turns else 0)
            group = float(diver[(x + way * nearest) % 256])
        return [
            *values,
            _part(speed(state, lane), 4),
            _part(closing, 4),
            float(ahead[0]),
            *(_part(t, FAR) for t in times),
            *(_part(t, 16) for t in times[:1]),
            _part(room[0], FAR),
            _part(room[1], FAR),
            _part(min(room), 16),
            group,
        ]

    def _divers(self, state: State) -> list[float]:
        values = []
        for name, (steps, first, last) in DIVES.items():
            lane = next(lane for lane in LANES if lane.name == name)
            there = objects(state, lane)
            clock = state[f"{name}_clock"]
            at = _offset(there[-1], state["frog_x"] + RIVER_REACH + lane.width // 2) if there else 0
            values += [
                float(first <= clock < last),
                (first - clock) % 256 / steps / 256,
                (last - clock) % 256 / steps / 256,
                _part(at, 128),
            ]
        nose = _offset(state["log_top_0_x"], state["frog_x"])
        there = float(state["level"] >= 2 and state["river_crocodile"] > 0)
        # The mouth takes a frog from 0 to 39 pixels behind the nose.
        return [*values, there, there * _part(nose - 20, 128), there * _part(nose - 20, 32)]

    def _creatures(self, state: State, row: int) -> list[float]:
        values = []
        for name in ("snake_0", "snake_1", "otter"):
            if not state[f"{name}_state"]:
                values += [0.0] * CREATURE
                continue
            right = state["otter_left"] == 0 if name == "otter" else state[f"{name}_right"] > 0
            its_row = (state[f"{name}_y"] + 2) >> 4
            to = _offset(state[f"{name}_x"], state["frog_x"])
            values += [
                1.0,
                _part(its_row - row, 12),
                float(its_row == row),
                float(its_row == row - 1),
                _part(to, 128),
                _part(to, 32),
                1.0 if right else -1.0,
            ]
        return values

    def _bays(self, state: State, drift: float) -> list[float]:
        x, clock = state["frog_x"], state["bay_clock"]
        even = state["level"] % 2 == 0
        values = []
        for bay in range(BAYS):
            filled = state[f"home_{bay}_filled"] > 0
            # Croc or fly, on its way or there.
            next_in = state["bay_crocodile"] == bay + 1
            fly = not even and state["bay_visitor"] == bay + 1
            to = BAY_X + BAY_APART * bay + (BAY_WIDTH - 1) / 2 - x
            arrives = to / drift if drift and to * drift > 0 else FAR
            values += [
                float(filled),
                float(even and next_in and clock < CROC_LEAVES and not filled),
                float(fly and not filled),
                _part(to, 256),
                _part(to, 24),
                float(abs(to) < BAY_WIDTH / 2),
                0.0 if filled else 1 - _part(arrives, FAR),
            ]
        if even:
            clocks = [(CROC_BITES - clock) % 256, (CROC_LEAVES - clock) % 256]
        else:
            clocks = [-clock % 256, (FLY_LEAVES - clock) % 256]
        values += [part / 256 for part in clocks]
        lady = state["lady_present"] > 0
        to = _offset(state["lady_x"], x)
        carried = float(state["lady_carried"] > 0)
        return [*values, float(lady), lady * _part(to, 128), carried]


def lane_count(state: State, lane: Lane) -> int:
    return len(objects(state, lane))


def _places(state: State, lane: Lane, only_last: bool = False) -> np.ndarray:
    """For every frog x, whether the lane is safe there now, dives aside."""
    river = lane.row in RIVER
    there = objects(state, lane)[-1:] if only_last else objects(state, lane)
    xs = np.arange(256)
    covered = np.zeros(256, dtype=bool)
    for x in there:
        covered |= (x - (RIVER_REACH if river else ROAD_REACH) - xs) % 256 < lane.width
    return covered if river else ~covered


def _landings(frogs: Frogs) -> dict[int, tuple[int, int, int]]:
    """(frame, x, y) where each hop that is not deadly ends. Under a filled bay a hop stands still
    while the river carries the frog on, so it can end late or, within LATE beats, not at all."""
    landings = {}
    for beat in range(LATE + 1):
        for i in np.flatnonzero(~frogs.dead & (frogs.bay < 0) & (frogs.left == 0)).tolist():
            landings.setdefault(i, (int(frogs.frame[i]), int(frogs.x[i]), int(frogs.y[i])))
        if beat == LATE or not (frogs.on & (frogs.left > 0)).any():
            return landings
        for _ in range(BEAT):
            frogs.step(False)
    return landings


def _stay(board: Forecast, frame: int, x: int, y: int) -> int:
    """Frames a frog at rest there after `frame` frames lives if it stays, up to SOON."""
    row = y >> 4
    times = np.arange(frame + 1, min(frame + SOON, board.frames) + 1)
    if row == HOME:
        return 0
    carried = board.shift[row] - board.shift[row][frame] if row in RIVER else np.zeros(1, int)
    before = x + (carried[times - 1] if row in RIVER else np.zeros(len(times), int))
    after = x + (carried[times] if row in RIVER else np.zeros(len(times), int))
    fine = board.safe[times, row, before % 256] & board.safe_between[times, row, before % 256]
    fine &= ~board.bitten[times, row, after % 256]
    if row == TOP:
        fine &= ~board.mouth[times, before % 256]
    if row in RIVER:
        fine &= (after >= 8) & (after < 0xE7)
    ends = np.flatnonzero(~fine)
    return int(ends[0]) if len(ends) else len(times)
