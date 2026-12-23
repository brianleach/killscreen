"""What waiting and each hop lead to: the chance to get home or still be safe a second or two later.

killscreen.frogger_planner's table answers that for ten seconds and every place, which takes far
too long for a view. This one looks AHEAD frames. Where a hop from a place ends depends on
the lanes alone, so those ends are kept from one state to the next for as long as the lanes run as
forecast, and only the chances are worked out for each state. Keeping them changes no value: a new
Ahead gives the same for any single state.

It knows what killscreen.frogger_route.Forecast knows, so no snake, otter, crocodile or lane
speed still to come.
"""

from __future__ import annotations

import numpy as np

from killscreen.frogger_route import (
    BAYS,
    FIRST,
    HOP,
    HOPS,
    LANES,
    LATE,
    LEFT_EDGE,
    LEFT_LIMIT,
    MOVING,
    RIGHT_EDGE,
    RIGHT_LIMIT,
    RIVER,
    START,
    STRIDE,
    STRIP,
    TOP,
    Creatures,
    Forecast,
    Frogs,
    State,
    bay_open,
    frames_left,
    objects,
)
from killscreen.frogger_view import FroggerView, frogger_feature_count, in_play

MOVES = tuple(HOPS)
BEAT = 5  # frames in a step
AHEAD = 100  # frames looked ahead
STICKY = 0.25  # how often the action before is played again
STAY = 1 - STICKY
HURRY = 0.9998  # what a step costs, so that of two ways as safe the quicker is worth more
# What it is worth to be alive at the end of the look, on firm ground or not.
FIRM, AFLOAT = 0.8, 0.5
CLOSE = 0.1  # how much less than the best move's worth counts as far off
KEPT = 400  # frames of lanes worked out at once
MORE = 6  # steps whose ends are worked out together
LONGEST = HOP // BEAT + LATE  # steps a hop can take
XS = np.arange(8, 240)
ROWS = np.arange(TOP, START + 1)
WIDTH = 256
CELLS = len(ROWS) * WIDTH
EVERY = np.arange(CELLS)
ROW_OF, X_OF = EVERY // WIDTH + TOP, EVERY % WIDTH
WAYS = np.array(list(HOPS.values()))
# Hops there are not, by move and place.
NONE = np.stack(
    [np.zeros(CELLS, dtype=bool), ROW_OF == START, X_OF < LEFT_LIMIT, X_OF >= RIGHT_LIMIT]
)
NO_CREATURES = dict.fromkeys(("snake_0_state", "snake_1_state", "otter_state"), 0)
# The rows that carry a frog.
DRIFTS = np.array([row in RIVER for row in range(17)])


def _place(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return ((y >> 4) - TOP) * WIDTH + (x & 255)


class Ends:
    """Where five frames of waiting and each hop end, for every place on the board at one time.

    An end is a place counted from this time's first one on, CELLS more for each step later.
    """

    def __init__(self, board: Forecast, frame: int) -> None:
        self.wait = np.zeros(CELLS, dtype=np.int64)
        self.lives = np.zeros(CELLS, dtype=np.float32)
        self.hop = np.zeros((len(MOVES), CELLS), dtype=np.int64)
        self.lands = np.zeros((len(MOVES), CELLS), dtype=np.float32)
        rows, columns = board.safe[frame + 1, ROWS][:, XS].nonzero()
        rows, xs = ROWS[rows], XS[columns]
        here = _place(rows << 4, xs)
        self.wait[here], alive = _move(board, frame, here, (0, 0), BEAT)
        self.wait[here] += CELLS
        self.lives[here] = alive * HURRY
        here = here[rows > TOP]
        for i, way in enumerate(HOPS.values()):
            place = here[~NONE[i, here]]
            self.hop[i, place], alive = _move(board, frame, place, way, HOP)
            self.hop[i, place] += HOP // BEAT * CELLS
            self.lands[i, place] = alive * HURRY ** (HOP // BEAT)
        # Left to _top_row: presses the game had not read when their step ended (move, place), and
        # the hops that get home (bay, frames, move, place).
        self.unread = np.zeros((2, 0), dtype=np.int64)
        self.homes: list[tuple[int, int, np.ndarray, np.ndarray]] = []


def _top_row(board: Forecast, first: int, ends: list[Ends]) -> None:
    """Fill in the hops from the top river row, which depend on the bays filled, for the ends of
    one step after another from the first."""
    steps, xs = board.safe[first * BEAT + 1 :: BEAT, TOP, XS][: len(ends)].nonzero()
    which = np.repeat(np.arange(len(MOVES)), len(xs))
    steps, here = np.tile(steps, len(MOVES)), np.tile(XS[xs], len(MOVES))
    there = ~NONE[which, here]
    which, steps, here = which[there], steps[there], here[there]
    frames = (first + steps) * BEAT
    frogs = Frogs(board, frames.copy(), here, np.full(len(here), TOP << 4), WAYS[which])
    hop, lands = np.zeros(len(here), dtype=np.int64), np.zeros(len(here), dtype=np.float32)
    waiting, unread = np.ones(len(here), dtype=bool), np.zeros(len(here), dtype=bool)
    for frame in range(1, LONGEST * BEAT + 1):
        frogs.step(frame <= BEAT + 1)
        if frame % BEAT:
            continue
        landed = waiting & frogs.on & (frogs.left == 0) & ((frame >= HOP) | frogs.wants)
        hop[landed] = frame // BEAT * CELLS + _place(frogs.y[landed], frogs.x[landed])
        lands[landed] = HURRY ** (frame // BEAT)
        unread |= landed & frogs.wants
        waiting &= ~landed
        if frame >= HOP and not (waiting & frogs.on).any():
            break
    home, when = frogs.bay >= 0, frogs.when - frames
    for step, end in enumerate(ends):
        end.hop[:, :WIDTH], end.lands[:, :WIDTH] = 0, 0
        mine = steps == step
        at = which[mine], here[mine]
        end.hop[at], end.lands[at] = hop[mine], lands[mine]
        end.unread = np.stack([which[mine & unread], here[mine & unread]])
        got_in = mine & home
        ways = zip(frogs.bay[got_in].tolist(), when[got_in].tolist(), strict=True)
        end.homes = [
            (bay, frame, which[there], here[there])
            for bay, frame in sorted(set(ways))
            for there in [got_in & (frogs.bay == bay) & (when == frame)]
        ]


def _move(
    board: Forecast, frame: int, here: np.ndarray, way: tuple[int, int], frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """Where frogs from these places are after a wait or one hop, and whether they live.

    Frogs does the same one frog at a time. Here all make the same move, so all are equally far
    between two rows. Not for hops from the top river row.
    """
    rows, x = ROW_OF[here], X_OF[here]
    alive = np.ones(len(here), dtype=bool)
    up = 0
    for t in range(frame + 1, frame + frames + 1):
        if way[1] <= 0 and up <= 0x33 - ((TOP + 1) << 4) or not up:
            alive &= ~(board.mouth[t].take(x & 255) & ((rows << 4) + up < 0x33))
        if way != (0, 0) and FIRST <= t - frame < FIRST + MOVING:
            x = x + STRIDE * way[0]
            up += STRIDE * way[1]
        over, part = up >> 4, up & 15
        if part < 9:
            alive &= board.safe[t].take(((rows + over) << 8) + (x & 255))
        if part == 0 or part >= 6:
            alive &= board.safe_between[t].take(((rows + ((up + 15) >> 4)) << 8) + (x & 255))
        if part < 3 or part >= 12:
            carried = rows + over + (part >= 12)
            drift = DRIFTS[carried] * board.drift[t].take(carried)
            x = x + drift
            alive &= (drift == 0) | ((x >= LEFT_EDGE) & (x < RIGHT_EDGE))
    return _place((rows << 4) + up, x), alive


class Ahead:
    def __init__(self) -> None:
        self.board: Forecast | None = None
        self.ends: list[Ends] = []
        self.filled: tuple[bool, ...] = ()

    def values(self, state: State, held: str) -> dict[str, float]:
        """What waiting and every hop there is are worth, given the action played last."""
        left = frames_left(state)
        steps = max(min(AHEAD, left) // BEAT, 1)
        now = self._now(state, steps)
        bitten = self._bitten(state, now, steps)
        size = (steps + LONGEST) * CELLS
        # What a place is worth with the stick let go, with it held for good, and landed on after a
        # hop each way; and after a press the game has not read, by step, on the top row.
        free, stuck = np.zeros(size, np.float32), np.zeros(size, np.float32)
        after = np.zeros((len(MOVES), size), np.float32)
        unread = np.zeros((len(MOVES), steps + LONGEST, WIDTH), np.float32)
        if left > AHEAD:
            end = np.where((ROW_OF == STRIP) | (ROW_OF == START), FIRM, AFLOAT).astype(np.float32)
            end = np.tile(end, LONGEST)
            free[steps * CELLS :] = stuck[steps * CELLS :] = after[:, steps * CELLS :] = end
            unread[:, steps:] = AFLOAT
        for step in range(steps - 1, -1, -1):
            ends, base = self.ends[now + step], step * CELLS
            lives, lands = ends.lives, ends.lands
            if bitten is not None:
                stays, hopping, landing = (part[step] for part in bitten)
                lives = lives * ~stays
                lands = lands * ~(hopping | landing[ends.hop % CELLS])
            idle = free.take(ends.wait + base) * lives
            idle_held = stuck.take(ends.wait + base) * lives
            hops = np.stack([after[i].take(ends.hop[i] + base) for i in range(len(MOVES))]) * lands
            if ends.unread.size:
                way, x = ends.unread
                later, place = np.divmod(ends.hop[way, x], CELLS)
                hops[way, x] = unread[way, step + later, place] * lands[way, x]
            for bay, when, way, x in ends.homes:
                hops[way, x] = bay_open(state, step * BEAT + when, bay) * HURRY**2
            here = slice(base, base + CELLS)
            best = hops.max(axis=0)
            free[here] = np.maximum(idle, STAY * best + STICKY * idle)
            stuck[here] = wait = STAY * idle + STICKY * idle_held
            # A stick still held after a hop does not hop that way again.
            again = STAY * hops + STICKY * idle_held
            order = again.argmax(axis=0)
            first = np.maximum(again[order, EVERY], wait)
            again[order, EVERY] = 0
            second = np.maximum(again.max(axis=0), wait)
            for i in range(len(MOVES)):
                after[i, here] = STAY * free[here] + STICKY * np.where(order == i, second, first)
            same = np.where(NONE[:, :WIDTH], idle[:WIDTH], hops[:, :WIDTH])
            others = np.maximum(idle[:WIDTH], best[:WIDTH])
            unread[:, step] = np.maximum(STAY * others + STICKY * same, same)
        at = _place(state["frog_y"], state["frog_x"])
        ways = {move: float(hops[i, at]) for i, move in enumerate(MOVES) if not NONE[i, at]}
        return _worth(ways, float(idle[at]), float(idle_held[at]), state, held)

    def _now(self, state: State, steps: int) -> int:
        """Which of the kept ends are this moment's, after working out those that are missing."""
        need = (steps + MORE + LONGEST) * BEAT + 1
        now = self._found(state)
        if now is None or now * BEAT + need > KEPT:
            self.ends = [] if now is None else self.ends[now:]
            self.board, now = Forecast(state | NO_CREATURES, KEPT), 0
        filled = tuple(state[f"home_{bay}_filled"] > 0 for bay in range(BAYS))
        if filled != self.filled:
            for bay in range(BAYS):
                self.board.state = self.board.state | {f"home_{bay}_filled": int(filled[bay])}
            _top_row(self.board, now, self.ends[now:])
            self.filled = filled
        done = len(self.ends)
        if done < now + steps:
            # A few at once are quicker.
            more = range(done, max(now + steps, done + MORE))
            self.ends += [Ends(self.board, step * BEAT) for step in more]
            _top_row(self.board, done, self.ends[done:])
        return now

    def _found(self, state: State) -> int | None:
        """How many steps into the kept board the lanes are, and go on, as in this state."""
        if self.board is None:
            return None
        then = self.board.state
        frame = (state["pairs_clock"] - then["pairs_clock"]) % 256
        if frame % BEAT or frame // BEAT > len(self.ends):
            return None
        if (state["threes_clock"] - then["threes_clock"] - 2 * frame) % 256:
            return None
        for lane in LANES:
            if objects(state, lane) != self.board.objects(lane, frame):
                return None
            if _pace(state, lane.row - TOP) != _pace(then, lane.row - TOP, frame):
                return None
        if [state["level"] < 2, state["level"] < 5] != [then["level"] < 2, then["level"] < 5]:
            return None
        passing = state["log_top_0_x"] == 0
        if state["level"] < 5:
            crocodile = state["level"] >= 2 and (state["river_crocodile"] + passing) % 2 == 1
        else:
            crocodile = state["river_crocodile"] > 0 or passing
        return frame // BEAT if self.board.crocodile[frame + 1] == crocodile else None

    def _bitten(self, state: State, now: int, steps: int) -> tuple[np.ndarray, ...] | None:
        """By step: where a frog who waits, who is on his way by each hop, and who lands, is got."""
        if not any(state[name] for name in NO_CREATURES):
            return None
        frame, frames = now * BEAT, steps * BEAT + HOP
        shift = {row: s[frame:][: frames + 1] - s[frame] for row, s in self.board.shift.items()}
        bitten = Creatures(state, shift, frames).bitten
        starts = np.arange(steps) * BEAT
        stays = np.zeros((steps, CELLS), dtype=bool)
        hopping = np.zeros((steps, len(MOVES), CELLS), dtype=bool)
        for row in np.flatnonzero(bitten.any(axis=(0, 2))):
            carried = shift[row] if row in RIVER else np.zeros(frames + 1, dtype=np.int64)
            cells = slice((row - TOP) * WIDTH, (row - TOP + 1) * WIDTH)
            stays[:, cells] = _met(bitten[:, row], carried, starts, 0, BEAT)
            for i, (right, down) in enumerate(HOPS.values()):
                # A hop up or down is level with the row only until it starts.
                level = FIRST - 1 if down else HOP
                hopping[:, i, cells] = _met(bitten[:, row], carried, starts, right, level)
        landing = bitten[starts + HOP, TOP : START + 1].reshape(steps, CELLS)
        return stays, hopping, landing


def _met(
    bitten: np.ndarray, carried: np.ndarray, starts: np.ndarray, right: int, frames: int
) -> np.ndarray:
    """By start and x: whether a frog who hops `right` along a row is bitten in so many frames."""
    after = np.arange(1, frames + 1)
    times = starts[:, None] + after
    moved = STRIDE * right * np.clip(after - FIRST + 1, 0, MOVING)
    moved = moved + carried[times] - carried[starts][:, None]
    return bitten[times[..., None], (np.arange(WIDTH) + moved[..., None]) & 255].any(axis=1)


def _pace(state: State, lane: int, frames: int = 0) -> tuple[int, ...]:
    """A lane's speed, and the frames until it next moves, `frames` frames later."""
    rate, slow = state[f"lane_{lane}_rate"], state[f"lane_{lane}_slow"]
    wait = state[f"lane_{lane}_wait"]
    if not slow:
        return rate, slow, max(wait - frames, 0)
    every = max(rate, 1)
    wait = (wait or every) - frames
    return rate, slow, wait if wait > 0 else wait % every or every


def _worth(
    ways: dict[str, float], idle: float, idle_held: float, state: State, held: str
) -> dict[str, float]:
    """From what each hop is worth once it starts, what it is worth to choose it."""
    if held not in MOVES:
        return {"noop": idle} | {m: STAY * way + STICKY * idle for m, way in ways.items()}
    if not state[f"held_{held}"]:
        # The game has not read the press: held on, it hops.
        again = ways.get(held, idle)
        return {"noop": STAY * idle + STICKY * again} | {
            m: STAY * way + STICKY * again for m, way in ways.items()
        }
    worth = {m: STAY * way + STICKY * idle_held for m, way in ways.items()}
    # A stick held on does nothing.
    return {"noop": STAY * idle + STICKY * idle_held} | worth | {held: idle_held}


class FroggerAheadView(FroggerView):
    """The frogger view, then what waiting and each hop lead to and how far that is off the best.

    A hop there is not is worth 0. The last CLOSE is stretched, as good moves differ little.
    """

    def __init__(self) -> None:
        self._ahead = Ahead()

    def observe(self, state: State, held: str) -> np.ndarray:
        seen = super().observe(state, held)
        worth = np.zeros(1 + len(MOVES), dtype=np.float32)
        off = np.zeros_like(worth)
        if in_play(state) and TOP <= state["frog_y"] >> 4 <= START:
            found = self._ahead.values(state, held)
            worth[:] = [found.get(move, 0.0) for move in ("noop", *MOVES)]
            off = np.minimum((worth.max() - worth) / CLOSE, 1)
        return np.concatenate([seen, worth, off])


FROGGER_VIEWS = {"frogger": FroggerView, "frogger_ahead": FroggerAheadView}


def frogger_view_size(mode: str) -> int:
    return frogger_feature_count() + (2 * (1 + len(MOVES)) if mode == "frogger_ahead" else 0)
