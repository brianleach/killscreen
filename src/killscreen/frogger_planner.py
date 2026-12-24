"""Pick the frog's next hop from a table of the chance to get home from every place and time.

The board can be forecast (killscreen.frogger_route), so no save states are needed. For one
forecast this works backwards from its last frame: for every fifth frame, row and x it finds
the move with the best chance of getting home, given that sticky actions make some hops start
5 frames late and leave some sticks held after the landing. The table serves until the board
no longer matches the forecast, or is half used up.

It needs an env with until_ready=True and frame_skip=5: one choice for each time the frog can
hop. The table knows the snakes and the otter on the board, not those still to come.
"""

from __future__ import annotations

import numpy as np

from killscreen.env import KillscreenEnv
from killscreen.frogger_route import (
    HOP,
    HOPS,
    LANES,
    LATE,
    LEFT_LIMIT,
    RIGHT_LIMIT,
    START,
    STRIP,
    TOP,
    Forecast,
    Frogs,
    State,
    frames_left,
    objects,
)

WAIT = "noop"
MOVES = tuple(HOPS)
BEAT = 5  # frames in a step
HORIZON = 640
# When only a snake or an otter is not as forecast, just this many frames are worked out anew.
CREATURES_AHEAD = 160
# What five frames cost, so that of two ways as safe the quicker is taken.
HURRY = 0.9998
# The chance to get home put on being alive at the end of the table, on firm ground or not.
FIRM, AFLOAT = 0.8, 0.5
XS = np.arange(8, 240)
ROWS = np.arange(TOP, START + 1)


class Table:
    """The chance to get home from [step, row, x], and with which move, for one forecast."""

    def __init__(
        self,
        state: State,
        sticky: float,
        horizon: int = HORIZON,
        before: Table | None = None,
        frame: int = 0,
    ) -> None:
        """With `before`, a table whose frame `frame` is now and whose lanes and bays still hold,
        only `horizon` frames are worked out and the rest is taken from it."""
        left = frames_left(state)
        self.steps = max(min(horizon, left) // BEAT, 1)
        self.state, self.sticky = state, sticky
        # The steps after the last one worked out hold what is known of the time after it.
        length = self.steps + 3 + LATE if before is None else len(before.free) - frame // BEAT
        self.board = Forecast(state, length * BEAT)
        size = (length, 16, 256)
        # With the stick let go; with it still held one way after a hop; and held for good, with
        # nothing to do but let go.
        self.free = np.zeros(size)
        self.held = np.zeros((len(MOVES), *size))
        # The same with a press the game has not read, as under a filled bay: it still hops.
        self.pressed = np.zeros((len(MOVES), *size))
        self.stuck = np.zeros(size)
        # What those come from: each hop once it starts (-1 where there is none), and five
        # frames of nothing with the stick let go and with it held.
        self.hops = np.zeros((len(MOVES), *size))
        self.idle, self.idle_held = np.zeros(size), np.zeros(size)
        if before is not None:
            old = slice(frame // BEAT + self.steps, None)
            self.free[self.steps :] = before.free[old]
            self.stuck[self.steps :] = before.stuck[old]
            self.held[:, self.steps :] = before.held[:, old]
            self.pressed[:, self.steps :] = before.pressed[:, old]
        elif left > horizon:
            for table in (self.free, self.stuck, *self.held, *self.pressed):
                table[self.steps :, TOP : START + 1, XS] = AFLOAT
                table[self.steps :, [STRIP, START], XS[0] : XS[-1] + 1] = FIRM
        for step in range(self.steps - 1, -1, -1):
            self._fill(step)

    def _fill(self, step: int) -> None:
        frame = step * BEAT
        alive = self.board.safe[frame + 1, TOP : START + 1, XS[0] : XS[-1] + 1]
        rows, columns = np.nonzero(alive)
        rows, xs = ROWS[rows], XS[columns]
        ys = rows << 4
        stay = 1 - self.sticky

        still = Frogs(self.board, frame, xs, ys, np.zeros((len(xs), 2), dtype=np.int64))
        for _ in range(BEAT):
            still.step(True)
        there = (step + 1, still.y >> 4, still.x & 255)
        free = np.where(still.dead, 0.0, self.free[there]) * HURRY
        stuck = np.where(still.dead, 0.0, self.stuck[there]) * HURRY
        wait = stay * free + self.sticky * stuck

        gone = self._hops(step, xs, ys)
        gone[MOVES.index("left"), xs < LEFT_LIMIT] = -1.0
        gone[MOVES.index("right"), xs >= RIGHT_LIMIT] = -1.0
        gone[MOVES.index("down"), rows == START] = -1.0

        self.hops[:, step, rows, xs] = gone
        self.idle[step, rows, xs], self.idle_held[step, rows, xs] = free, stuck
        options = np.concatenate([free[None], stay * gone + self.sticky * free])
        self.free[step, rows, xs] = options.max(axis=0)
        self.stuck[step, rows, xs] = wait
        options = np.concatenate([wait[None], stay * gone + self.sticky * stuck])
        for i in range(len(MOVES)):
            way = options.copy()
            way[i + 1] = -1.0
            self.held[i, step, rows, xs] = way.max(axis=0)
            again = np.where(gone[i] < 0, free, gone[i])
            ways = np.concatenate([free[None], gone]) * stay + self.sticky * again
            ways[i + 1] = again
            self.pressed[i, step, rows, xs] = ways.max(axis=0)

    def _hops(self, step: int, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """What each hop is worth once it starts, for every frog: [move, frog]."""
        count = len(xs)
        ways = np.repeat(np.array(list(HOPS.values())), count, axis=0)
        frame = step * BEAT
        frogs = Frogs(self.board, frame, np.tile(xs, 4), np.tile(ys, 4), ways)
        which = np.repeat(np.arange(4), count)
        worth = np.zeros(4 * count)
        waiting = np.ones(4 * count, dtype=bool)
        for frames in range(1, HOP + LATE * BEAT + 1):
            frogs.step(frames <= BEAT + 1)
            if frames % BEAT:
                continue
            landed = waiting & ~frogs.dead & (frogs.bay < 0) & (frogs.left == 0)
            landed &= (frames >= HOP) | frogs.wants
            if landed.any():
                there = (step + frames // BEAT, frogs.y[landed] >> 4, frogs.x[landed] & 255)
                stick = (which[landed], *there)
                value = (1 - self.sticky) * self.free[there] + self.sticky * self.held[stick]
                # A press not read yet ends its step at once, so it is the action played last.
                value = np.where(frogs.wants[landed], self.pressed[stick], value)
                worth[landed] = value * HURRY ** (frames // BEAT)
                waiting &= ~landed
            if frames >= HOP and not (waiting & frogs.on).any():
                break
        home = frogs.bay >= 0
        for bay, when in set(zip(frogs.bay[home].tolist(), frogs.when[home].tolist(), strict=True)):
            there = (frogs.bay == bay) & (frogs.when == when)
            worth[there] = self.board.bay_open(when, bay) * HURRY**2
        return worth.reshape(4, count)

    def options(self, at: tuple[int, int, int], held: str, read: bool = True) -> dict[str, float]:
        """What every action is worth at (step, row, x), given the one the stick still holds and
        whether the game has read it: if not, it hops when it is held on."""
        if held in MOVES and not read:
            idle, hops = self.idle[at], self.hops[(slice(None), *at)]
            again = hops[MOVES.index(held)]
            again = idle if again < 0 else again
            worth = {WAIT: (1 - self.sticky) * idle + self.sticky * again}
            for move, hop in zip(MOVES, hops, strict=True):
                if hop >= 0:
                    worth[move] = (1 - self.sticky) * hop + self.sticky * again
            return {name: float(value) for name, value in worth.items()}
        worth = {WAIT: self.stuck[at] if held in MOVES else self.idle[at]}
        idle = self.idle_held[at] if held in MOVES else self.idle[at]
        for move, hop in zip(MOVES, self.hops[(slice(None), *at)], strict=True):
            if move == held:
                worth[move] = idle
            elif hop >= 0:
                worth[move] = (1 - self.sticky) * hop + self.sticky * idle
        return {name: float(value) for name, value in worth.items()}

    def matches(self, state: State, frame: int) -> bool:
        """Whether the lanes and bays are still as forecast, and no new frog has a fuller clock."""
        then = self.state
        if frames_left(state) > frames_left(then):
            return False
        same = ("level", "homes_filled", "bay_crocodile")
        if any(state[key] != then[key] for key in same):
            return False
        return all(objects(state, lane) == self.board.objects(lane, frame) for lane in LANES)


class FroggerPlanner:
    """Plans for one env. Call `choose` before each step."""

    def __init__(self, env: KillscreenEnv, *, seed: int = 0) -> None:
        if not env.until_ready or env.frame_skip != BEAT:
            raise ValueError(f"the planner needs an env with until_ready=True, frame_skip={BEAT}")
        self.env = env
        self.names = env.game.action_names()
        self.forget()

    def forget(self) -> None:
        """Drop the table."""
        self.table: Table | None = None
        self.frame = 0
        self.scores: dict[str, float] | None = None

    def choose(self, last_action: int) -> int:
        """The next action, given the one the env played last, which its stick may still hold."""
        env = self.env
        state = env.last_state
        self.frame += len(env.step_states) * BEAT
        table = self.table
        sticky = env.sticky_action_prob
        if table is None or self.frame > self.good_for or not table.matches(state, self.frame):
            self.table = table = Table(state, sticky)
            self.good_for, self.fresh, self.frame = table.steps * BEAT // 2, table.steps * BEAT, 0
        elif self.frame > self.fresh or not table.board.creatures_match(state, self.frame):
            self.table = table = Table(state, sticky, CREATURES_AHEAD, table, self.frame)
            self.good_for, self.fresh = self.good_for - self.frame, CREATURES_AHEAD // 2
            self.frame = 0
        at = (self.frame // BEAT, state["frog_y"] >> 4, state["frog_x"])
        held = self.names[last_action]
        read = held not in MOVES or state[f"held_{held}"] > 0
        self.scores = table.options(at, held, read)
        return self.names.index(max(self.scores, key=self.scores.__getitem__))
