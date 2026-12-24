"""What waiting and each hop lead to: the chance to get home or still be safe a second or two later.

killscreen.frogger_planner's table answers that for ten seconds and every place, which takes far
too long for a view. This one looks AHEAD frames. Where a hop from a place ends depends on
the lanes alone, so those ends are kept from one state to the next for as long as the lanes run as
forecast, and only the chances are worked out for each state, for the places the frog can get to.
Keeping the ends changes no value: a new Ahead gives the same for any single state. An Ahead takes
18 MB and does not grow.

It knows what killscreen.frogger_route.Forecast knows, so no snake, otter, crocodile or lane
speed still to come.
"""

from __future__ import annotations

import numpy as np

from killscreen.frogger_route import (
    BAY_APART,
    BAY_WIDTH,
    BAY_X,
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
    bays_open,
    frames_left,
    objects,
    turns,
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
MORE = 10  # steps whose ends are worked out together
LONGEST = HOP // BEAT + LATE  # steps a hop can take
ROWS = np.arange(TOP, START + 1)
WIDTH = 256
CELLS = len(ROWS) * WIDTH
ROW_OF, X_OF = np.divmod(np.arange(CELLS), WIDTH)
ROW_OF = ROW_OF + TOP
# Waiting, then the hops.
WAYS = np.array([(0, 0), *HOPS.values()])
UP = 1 + MOVES.index("up")
# Hops there are, by way and place. None starts from the screen's edges.
THERE = np.stack(
    [ROW_OF > 0, ROW_OF > 0, ROW_OF < START, X_OF >= LEFT_LIMIT, X_OF < RIGHT_LIMIT]
) & ((X_OF >= 8) & (X_OF < 240))
NO_CREATURES = dict.fromkeys(("snake_0_state", "snake_1_state", "otter_state"), 0)
# The rows that carry a frog.
DRIFTS = np.array([row in RIVER for row in range(17)])
# What a place is worth is kept in tables of SIZE, one after another: with the stick let go; landed
# on after each hop; the same with a press the game has not read; and at HOME, what getting into
# each bay is worth, by step, bay (for a row) and frames since the step (for x).
SIZE = (AHEAD // BEAT + LONGEST) * CELLS
LANDED = SIZE * np.arange(len(WAYS))
UNREAD = LANDED + SIZE * len(MOVES)
HOME = UNREAD[-1] + SIZE


def _place(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return ((y >> 4) - TOP) * WIDTH + (x & 255)


class Ahead:
    def __init__(self) -> None:
        self.board: Forecast | None = None
        self.done = 0  # steps of the board whose ends are known
        # Where five frames of waiting and each hop end, by step, way and place: an index into the
        # tables, for step 0. And what is left of its worth on the way there, 0 for a dead frog.
        size = (KEPT // BEAT, len(WAYS), CELLS)
        self.ends, self.lives = np.zeros(size, np.int32), np.zeros(size, np.float32)
        # Not cleared between states: what is left there is only ever counted 0 times.
        self.worth = np.zeros(HOME + SIZE, np.float32)
        self.stuck = np.zeros(SIZE, np.float32)  # with the stick held for good

    def values(self, state: State, held: str) -> dict[str, float]:
        """What waiting and every hop there is are worth, given the action played last."""
        left = frames_left(state)
        steps = max(min(AHEAD, left) // BEAT, 1)
        now = self._now(state, steps)
        bitten = self._bitten(state, now, steps)
        worth, stuck = self.worth, self.stuck
        tables = worth.reshape(-1, SIZE // CELLS, CELLS)
        end = np.zeros(CELLS)
        if left > AHEAD:
            end = np.where((ROW_OF == STRIP) | (ROW_OF == START), FIRM, AFLOAT)
        tables[:, steps:] = end
        stuck.reshape(-1, CELLS)[steps:] = end
        bays = bays_open(state, steps * BEAT + LONGEST * BEAT + 1) * HURRY**2
        for step in range(steps):
            frames = bays[:, step * BEAT :][:, : LONGEST * BEAT + 1]
            tables[-1, step].reshape(-1, WIDTH)[:BAYS, : frames.shape[1]] = frames

        # Only the places the frog can get to count: find them, then work back from the last step.
        at = _place(state["frog_y"], state["frog_x"])
        reached = np.zeros(SIZE, dtype=bool)
        reached[at] = True
        ways = []
        for step in range(steps):
            first = step * CELLS
            here = reached[first : first + CELLS].nonzero()[0]
            to, lives = self.ends[now + step][:, here], self.lives[now + step][:, here]
            if bitten is not None:
                on_the_way, landing = (part[step] for part in bitten)
                bites = on_the_way[:, here]
                bites[1:] |= landing[to[1:] % CELLS]
                lives *= ~bites | (to >= HOME)
            to += first
            reached[to[lives > 0] % SIZE] = True
            ways.append((here, to, lives))
        for step in range(steps - 1, -1, -1):
            here, to, lives = ways[step]
            got = worth.take(to) * lives
            idle, hops = got[0], got[1:]
            idle_held = stuck.take(to[0]) * lives[0]
            best = hops.max(axis=0)
            wait = STAY * idle + STICKY * idle_held
            free = np.maximum(idle, STAY * best + STICKY * idle)
            # A stick still held after a hop does not hop that way again, only the other three.
            again = STAY * hops + STICKY * idle_held
            pairs = np.maximum(again[::2], again[1::2])
            others = np.maximum(again[[1, 0, 3, 2]], pairs[[1, 1, 0, 0]])
            place = here + step * CELLS
            worth[place], stuck[place] = free, wait
            worth[LANDED[1:, None] + place] = STAY * free + STICKY * np.maximum(others, wait)
            top = np.searchsorted(here, WIDTH)
            if top:
                same = np.where(THERE[1:, here[:top]], hops[:, :top], idle[:top])
                either = np.maximum(idle[:top], best[:top])
                worth[UNREAD[1:, None] + place[:top]] = np.maximum(
                    STAY * either + STICKY * same, same
                )
        found = {move: float(hops[i, 0]) for i, move in enumerate(MOVES) if THERE[1 + i, at]}
        return _worth(found, float(idle[0]), float(idle_held[0]), state, held)

    def _now(self, state: State, steps: int) -> int:
        """Which of the kept steps is this moment's, after working out those that are missing."""
        now = self._found(state)
        if now is None or (now + steps + MORE + LONGEST) * BEAT + 1 > KEPT:
            self.board, self.done, now = Forecast(state | NO_CREATURES, KEPT), 0, 0
        if self.done < now + steps:
            # A few at once are quicker.
            more = max(now + steps - self.done, MORE)
            first = self.done * BEAT
            soon = slice(first, first + (more - 1) * BEAT + HOP + 1)
            board = self.board
            tables = [turns(part[soon]) for part in (board.safe, board.safe_between, board.mouth)]
            for i in range(len(WAYS)):
                self._move(tables, self.done, more, i)
            self._top_row(self.done, more)
            self.done += more
        return now

    def _move(self, tables: list[np.ndarray], step: int, steps: int, i: int) -> None:
        """The ends of a wait or one hop from every place, for so many steps from this one on.
        `tables` are the board's, turned, from this step on.

        Frogs does the same one frog at a time. Here all make the same move, so those of a row stay
        as far apart as they are. Not for a frog who meets a bay: _top_row sees to those.
        """
        (safe, between, mouth), (right, down) = tables, WAYS[i]
        frames = HOP if i else BEAT
        starts = np.arange(steps)[:, None] * BEAT
        drifts = self.board.drift[step * BEAT :]
        alive = np.ones((steps, len(ROWS), WIDTH), dtype=bool)
        # How far right the frogs of each row are by now, and the least and most while carried.
        x = np.zeros((steps, len(ROWS)), dtype=np.int64)
        least, most, up = x + WIDTH, x - WIDTH, 0
        for frame in range(1, frames + 1):
            t = starts + frame
            low = np.searchsorted(ROWS << 4, 0x33 - up)
            if low:
                alive[:, :low] &= ~mouth[t, x[:, :low] & 255]
            if FIRST <= frame < FIRST + MOVING:
                x = x + STRIDE * right
                up += STRIDE * down
            over, part = up >> 4, up & 15
            if part < 9:
                alive &= safe[t, ROWS + over, x & 255]
            if part == 0 or part >= 6:
                alive &= between[t, ROWS + ((up + 15) >> 4), x & 255]
            if part < 3 or part >= 12:
                carried = ROWS + over + (part >= 12)
                drift = drifts[t, carried] * DRIFTS[carried]
                x = x + drift
                least = np.where(drift, np.minimum(least, x), least)
                most = np.where(drift, np.maximum(most, x), most)
        places = np.arange(WIDTH)
        alive &= places >= LEFT_EDGE - least[..., None]
        alive &= places < RIGHT_EDGE - most[..., None]
        later = frames // BEAT
        ends = LANDED[i] + later * CELLS + _place((ROWS[:, None] << 4) + up, places + x[..., None])
        alive = alive.reshape(steps, CELLS) & THERE[i]
        self.ends[step : step + steps, i] = np.where(alive, ends.reshape(steps, CELLS), 0)
        self.lives[step : step + steps, i] = alive * HURRY**later

    def _top_row(self, first: int, steps: int) -> None:
        """The ends of the hops from the top river row that may meet a bay."""
        board = self.board
        frames = np.arange(first, first + steps) * BEAT
        shift = board.shift[TOP]
        reach = STRIDE * MOVING + np.abs(shift[frames + HOP] - shift[frames]).max()
        meets = np.zeros((len(WAYS), WIDTH), dtype=bool)
        meets[UP] = True
        for bay in range(BAYS):
            if board.state[f"home_{bay}_filled"]:
                x = BAY_X + BAY_APART * bay
                meets[1:, max(x - reach, 0) : x + BAY_WIDTH + reach] = True
        meets &= THERE[:, :WIDTH]
        way, x = meets.nonzero()
        step = np.repeat(np.arange(steps), len(x))
        way, x = np.tile(way, steps), np.tile(x, steps)
        alive = board.safe[frames[step] + 1, TOP, x]
        step, way, x = step[alive], way[alive], x[alive]
        frogs = Frogs(board, frames[step], x, np.full(len(x), TOP << 4), WAYS[way])
        ends, lives = np.zeros(len(x), dtype=np.int64), np.zeros(len(x))
        waiting = np.ones(len(x), dtype=bool)
        for frame in range(1, LONGEST * BEAT + 1):
            frogs.step(frame <= BEAT + 1)
            if frame % BEAT:
                continue
            landed = waiting & frogs.on & (frogs.left == 0) & ((frame >= HOP) | frogs.wants)
            later = frame // BEAT
            table = np.where(frogs.wants, UNREAD[way], LANDED[way])
            place = _place(frogs.y, frogs.x)
            ends[landed] = (table + later * CELLS + place)[landed]
            lives[landed] = HURRY**later
            waiting &= ~landed
            if frame >= HOP and not (waiting & frogs.on).any():
                break
        home = frogs.bay >= 0
        ends[home] = (HOME + frogs.bay * WIDTH + frogs.when - frames[step])[home]
        lives[home] = 1
        kept = slice(first, first + steps)
        self.ends[kept, :, :WIDTH][:, meets] = 0
        self.lives[kept, :, :WIDTH][:, meets] = 0
        self.ends[first + step, way, x], self.lives[first + step, way, x] = ends, lives

    def _found(self, state: State) -> int | None:
        """How many steps into the kept board the lanes are, and go on, as in this state."""
        if self.board is None:
            return None
        then = self.board.state
        frame = (state["pairs_clock"] - then["pairs_clock"]) % 256
        if frame % BEAT or frame // BEAT > self.done:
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
        filled = [f"home_{bay}_filled" for bay in range(BAYS)]
        if any((state[bay] > 0) != (then[bay] > 0) for bay in filled):
            return None
        passing = state["log_top_0_x"] == 0
        if state["level"] < 5:
            crocodile = state["level"] >= 2 and (state["river_crocodile"] + passing) % 2 == 1
        else:
            crocodile = state["river_crocodile"] > 0 or passing
        return frame // BEAT if self.board.crocodile[frame + 1] == crocodile else None

    def _bitten(self, state: State, now: int, steps: int) -> tuple[np.ndarray, ...] | None:
        """By step: where a frog is got on his way, by way and place, and where one who lands is."""
        if not any(state[name] for name in NO_CREATURES):
            return None
        frame, frames = now * BEAT, steps * BEAT + HOP
        shift = {row: s[frame:][: frames + 1] - s[frame] for row, s in self.board.shift.items()}
        bitten = Creatures(state, shift, frames).bitten
        starts = np.arange(steps) * BEAT
        on_the_way = np.zeros((steps, len(WAYS), CELLS), dtype=bool)
        for row in np.flatnonzero(bitten.any(axis=(0, 2))):
            carried = shift[row] if row in RIVER else np.zeros(frames + 1, dtype=np.int64)
            cells = slice((row - TOP) * WIDTH, (row - TOP + 1) * WIDTH)
            turned = turns(bitten[:, row])
            for i, (right, down) in enumerate(WAYS):
                # A hop up or down is level with the row only until it starts.
                after = np.arange(1, 1 + (HOP if right else FIRST - 1 if down else BEAT))
                times = starts[:, None] + after
                moved = STRIDE * right * np.clip(after - FIRST + 1, 0, MOVING)
                moved = moved + carried[times] - carried[starts][:, None]
                on_the_way[:, i, cells] = turned[times, moved & 255].any(axis=1)
        landing = bitten[starts + HOP, TOP : START + 1].reshape(steps, CELLS)
        return on_the_way, landing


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
