"""How each way out of Pac-Man's tile holds up if the ghosts keep to their own rules.

The maze view says which tiles Pac-Man reaches before any ghost could. This one plays every
way he can run for the next AHEAD tiles, without turning back, against ghosts that steer as
the original's do: the target tile of each, the order they prefer ways in, their speeds, and
the clock that sends them to their corners and turns them round. Ghosts in the house and
frightened ones stay where they are; frightened ones are dangerous again when the time is up.

Ways here are numbered in the ghosts' order of preference: up, left, down, right.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from killscreen.features import MazeView, feature_count
from killscreen.game import GameDef
from killscreen.text import tile_position

AHEAD = 24
UP, LEFT, DOWN, RIGHT = range(4)
# From the maze view's ways (1-4: up, down, left, right) to these, and the order to report in.
OF_VIEW = (-1, UP, DOWN, LEFT, RIGHT)
VIEW_ORDER = [UP, DOWN, LEFT, RIGHT]
# Values for each way, then the two about the clock.
EACH = 4
# (column, row). Columns run right to left.
STEP = np.array([(0, -1), (1, 0), (0, 1), (-1, 0)])
# Where Blinky, Pinky, Inky and Clyde go when they scatter.
CORNERS = np.array([(2, -3), (25, -3), (0, 31), (27, 31)])
NO_UP = {(12, 11), (15, 11), (12, 23), (15, 23)}
FULL_SPEED = 75.75625 / 60  # pixels per frame
# From this level (counted from 0): percent of full speed for Pac-Man, a ghost, a ghost in the
# tunnel, and Blinky once few dots are left and again when fewer are, then those two counts.
# The counts are the game's own, from its level table at $0796.
SPEEDS = {
    0: (80, 75, 40, 80, 85, 20, 10),
    1: (90, 85, 45, 90, 95, 30, 15),
    2: (90, 85, 45, 90, 95, 40, 20),
    4: (100, 95, 50, 100, 105, 40, 20),
    5: (100, 95, 50, 100, 105, 50, 25),
    8: (100, 95, 50, 100, 105, 60, 30),
    11: (100, 95, 50, 100, 105, 80, 40),
    14: (100, 95, 50, 100, 105, 100, 50),
    18: (100, 95, 50, 100, 105, 120, 60),
    20: (90, 95, 50, 100, 105, 120, 60),
}
# Seconds ghosts stay frightened, by level; the last holds from there on.
FRIGHTENED = (6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1, 0, 1, 0)
# Seconds of scatter and chase in turn, from this level.
PHASES = {
    0: (7, 20, 7, 20, 5, 20, 5),
    1: (7, 20, 7, 20, 5, 1033, 1 / 60),
    4: (5, 20, 5, 20, 5, 1037, 1 / 60),
}


# A ghost's goal (column, row) as the number column * WIDE + row + LEAST, which makes every goal
# positive: Inky's can be 31 columns and 34 rows before the first.
WIDE = 128
LEAST = 32 * WIDE + 40
GOALS = 96 * WIDE
CORNER_GOALS = CORNERS @ (WIDE, 1) + LEAST


def ahead_feature_count(game: GameDef) -> int:
    return feature_count(game) + 4 * EACH + 2


def _from_level(table: dict[int, tuple], level: int) -> tuple:
    return table[max(start for start in table if start <= level)]


def phase_ends(level: int) -> np.ndarray:
    """Values of `mode_timer` at which the ghosts change between scatter and chase."""
    return np.cumsum(_from_level(PHASES, level)) * 60


def _along(way: int, x: int, y: int) -> float:
    """How much of its tile someone at pixel (x, y) has crossed, going `way`."""
    x, y = x & 7, y & 7
    return (7 - y, x, y, 7 - x)[way] / 8


class Runs(NamedTuple):
    """Every way to run AHEAD tiles from one tile without turning back, as a tree: for each
    number of tiles in turn, all runs of that length."""

    steps: list[slice]  # where the runs of each length are in the arrays below
    parent: np.ndarray  # which run of one tile less it goes on from, counted within those
    tile: np.ndarray
    way: np.ndarray
    begun: np.ndarray  # the way of the first tile
    fresh: np.ndarray  # whether the run is on this tile for the first time
    share: np.ndarray
    path: np.ndarray  # (AHEAD, full runs): where the parts of each full run are


class Look(NamedTuple):
    """What stays the same in all runs of one look ahead."""

    out: np.ndarray  # which ghosts are out
    scatter: bool  # whether they scatter at the start
    ends: np.ndarray
    speeds: tuple


class AheadView(MazeView):
    """The maze view, then for up, down, left and right: the share of runs still alive half way
    and at the end, how far the longest got, and the most dots a surviving one ate; then whether
    the ghosts scatter, and the time until that changes. All zeros while play is stopped."""

    def _build(self, vram: bytes) -> None:
        super()._build(vram)
        self.ways = self.next[:, [1, 3, 2, 4]]
        self.ghost_ways = self.ways.copy()
        for tile, at in enumerate(self.tiles):
            if at in NO_UP:
                self.ghost_ways[tile, UP] = -1
        col, row = self.where.T
        self.slow = (row == 14) & ((col <= 5) | (col >= 22))
        apart = self.where[:, None] - self.where
        self.far = (apart**2).sum(axis=2) > 64
        # By tile * 4 + way: the tile a ghost gets to, its own if there is a wall.
        own = np.arange(len(self.tiles))[:, None]
        self.enter = np.where(self.ghost_ways >= 0, self.ghost_ways, own).reshape(-1)
        # What each ghost makes for by Pac-Man's tile * 4 + way. Inky's still lacks Blinky's
        # tile, and Clyde's is for when he is far. The original adds the same number of columns
        # to the left when Pac-Man faces up.
        self.place = self.where @ (WIDE, 1)
        ahead = (STEP + np.where(np.arange(4)[:, None] == UP, STEP[LEFT], 0)) @ (WIDE, 1)
        here = np.repeat(self.place[:, None], 4, axis=1)
        aims = np.stack([here, here + 4 * ahead, 2 * (here + 2 * ahead), here], axis=2)
        self.aims = aims.reshape(-1, 4) + LEAST
        # Both are filled in as they are needed. Exits are kept as 1 to 4, by
        # (tile * 4 + way) * GOALS + goal.
        self.runs: dict[int, Runs] = {}
        self.exits = np.zeros(len(self.tiles) * 4 * GOALS, dtype=np.int8)

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        seen = super().observe(state, vram)
        return np.concatenate([seen, self._more(state, vram)])

    def _more(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        more = np.zeros(4 * EACH + 2, dtype=np.float32)
        playing = state["level_substate"] == 3 and not state["death_flag"]
        if playing and state["dots_remaining"]:
            more[: 4 * EACH] = self._runs(state, vram)[VIEW_ORDER].reshape(-1)
            more[-2:] = self._clock(state)
        return more

    def _clock(self, state: dict[str, int]) -> tuple[bool, float]:
        """Whether the ghosts scatter, and the time until that changes."""
        ends = np.append(phase_ends(state["level"]), 1e9)
        phase = int(np.searchsorted(ends, state["mode_timer"], side="right"))
        return phase % 2 == 0, min(ends[phase] - state["mode_timer"], 600) / 600

    def _runs(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        """The values for each way, as (4, EACH)."""
        spec = self.game.text
        assert spec is not None
        level = state["level"]
        speeds, ends = _from_level(SPEEDS, level), phase_ends(level)
        # Blinky in a hurry is exactly as fast as Pac-Man, so rounding decides who is first:
        # rewriting these sums changes what a trained net sees.
        tile_frames = 800 / (speeds[0] * FULL_SPEED)
        tiles = np.frombuffer(vram, dtype=np.uint8)[self.cells]
        energizers = tiles == spec.energizer_tile
        dots = (tiles == spec.dot_tile) | energizers

        x, y = state["pacman_x"], state["pacman_y"]
        start = self._tile(tile_position(self.game, x, y))
        facing = OF_VIEW[self.facing["pacman"]]
        first = np.empty(4)
        for to in range(4):
            if to % 2 == facing % 2:
                first[to] = 8 - 8 * _along(to, x, y)
            else:  # he has to reach the middle of the tile before he can turn
                first[to] = 4 + abs((x if to % 2 == 0 else y) % 8 - 4)
        first = np.maximum(first, 1) / (FULL_SPEED * speeds[0] / 100)

        if start not in self.runs:
            self.runs[start] = self._runs_from(start)
        runs = self.runs[start]
        food, energizer = dots[runs.tile] & runs.fresh, energizers[runs.tile] & runs.fresh
        frames = np.full(len(runs.tile), tile_frames)
        frames[runs.steps[0]] = first[runs.begun[runs.steps[0]]]
        frames = frames + food + 2 * energizer  # he stops for a moment to eat
        aims = self.aims[runs.tile * 4 + runs.way]

        timer = state["mode_timer"]
        scatter = np.searchsorted(ends, timer, side="right") % 2 == 0
        out, ghosts = self._ghosts(state, scatter, start, max(facing, 0))
        look = Look(out, scatter, ends, speeds)
        # The time ghosts stay harmless, the clock and the dots left are followed only if they
        # can make a difference before the longest run ends.
        if not energizer.any() and not ghosts["calm"].any():
            del ghosts["calm"]
        clock = left = None
        if ((ends > timer) & (ends <= timer + AHEAD * (tile_frames + 4))).any():
            clock = np.array([float(timer)])
        else:
            del ghosts["way"], ghosts["back"]
        if state["dots_remaining"] - AHEAD <= speeds[5]:
            left = np.array([state["dots_remaining"]])
        scared = FRIGHTENED[min(level, len(FRIGHTENED) - 1)] * 60
        alive = np.ones(1, dtype=bool)
        found = np.zeros((4, EACH))
        for step, part in enumerate(runs.steps):
            parent = runs.parent[part]
            ghosts = {name: values.take(parent, axis=0) for name, values in ghosts.items()}
            clock = None if clock is None else clock[parent]
            left = None if left is None else left[parent]
            spent = frames[part]
            met = self._move(look, ghosts, spent, runs.tile[part], aims[part], clock, left)
            alive = alive[parent] & ~met
            if not alive.any():
                break
            if clock is not None:
                calm = "calm" in ghosts and (ghosts["calm"] > 0).any(axis=1)
                clock = clock + np.where(calm, 0, spent)
            if left is not None:
                left = left - food[part]
            if "calm" in ghosts:
                ghosts["calm"][energizer[part][:, None] & out] = scared
            found[runs.begun[part][alive], 2] = (step + 1) / AHEAD
            if step == AHEAD // 2 - 1:
                np.add.at(found[:, 0], runs.begun[part][alive], runs.share[part][alive])
        else:
            begun = runs.begun[part][alive]
            np.add.at(found[:, 1], begun, runs.share[part][alive])
            # Added up in the order they are eaten.
            worth = food[runs.path[:, alive]] * (1 - np.arange(AHEAD) / 48)[:, None]
            np.maximum.at(found[:, 3], begun, worth.cumsum(axis=0)[-1] / AHEAD)
        return found

    def _runs_from(self, start: int) -> Runs:
        """The runs from tile `start`, whatever dots and ghosts are on the way."""
        way = np.flatnonzero(self.ways[start] >= 0)
        count = len(way)
        parent, begun, share = np.zeros(count, dtype=int), way, np.ones(count)
        tile, been = np.full(count, start), np.empty((0, count), dtype=int)
        path = been
        found, steps, size = [], [], 0
        for _ in range(AHEAD):
            tile, count = self.ways[tile, way], len(way)
            fresh = ~(been == tile).any(axis=0)
            found.append((parent, tile, way, begun, fresh, share))
            steps.append(slice(size, size + count))
            been = np.vstack([been, tile])
            path = np.vstack([path, np.arange(size, size + count)])
            full, size = path, size + count
            # Every way on but back, each a run of its own.
            options = self.ways[tile] >= 0
            options[np.arange(count), (way + 2) % 4] = False
            share = share / np.maximum(options.sum(axis=1), 1)
            parent, way = np.nonzero(options)
            begun, tile, share = begun[parent], tile[parent], share[parent]
            been, path = been[:, parent], path[:, parent]
        return Runs(steps, *map(np.concatenate, zip(*found, strict=True)), full)

    def _ghosts(
        self, state: dict[str, int], scatter: bool, pacman: int, facing: int
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Which ghosts are out, and as (1, ghosts): the tile of each, the way it entered it, the
        part of it crossed, the frames it stays harmless, the way it will leave, and in how many
        tiles it turns back (0: it does not)."""
        spec = self.game.text
        assert spec is not None
        rows = []
        for ghost in self.game.ghosts:
            x, y = state[f"{ghost.name}_x"], state[f"{ghost.name}_y"]
            at = tile_position(self.game, x, y)
            home = at not in self.number and (0 <= at[0] < spec.grid_width or at[1] < 0)
            way = max(OF_VIEW[self.facing[ghost.name]], 0)
            calm = state["energizer_timer"] / 2 if state[f"{ghost.name}_frightened"] else 0.0
            out = state[f"{ghost.name}_state"] == 0 and not home
            rows.append((out, self._tile(at), way, _along(way, x, y), calm))
        out, *values = (np.array(of) for of in zip(*rows, strict=True))
        ghosts = {n: v[None] for n, v in zip(("tile", "way", "part", "calm"), values, strict=True)}
        goals = self._goals(scatter, self.aims[[pacman * 4 + facing]], pacman, ghosts["tile"])
        ghosts["exit"] = self._leave(ghosts["tile"] * 4 + ghosts["way"], goals)
        ghosts["back"] = np.zeros_like(ghosts["tile"])
        return out, ghosts

    def _goals(
        self,
        scatter: np.ndarray | bool,
        aims: np.ndarray,
        pacman: np.ndarray | int,
        tile: np.ndarray,
    ) -> np.ndarray:
        """What each ghost, on its `tile`, makes for, as (runs, ghosts) numbers of goals."""
        goals = aims.copy()
        goals[:, 2] -= self.place[tile[:, 0]]
        goals[:, 3] = np.where(self.far[tile[:, 3], pacman], goals[:, 3], CORNER_GOALS[3])
        return np.where(scatter, CORNER_GOALS, goals)

    def _leave(self, entered: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """The way a ghost leaves the tile that it `entered` (tile * 4 + way). Back only if it
        must."""
        at = entered * GOALS + goal
        exits = self.exits[at]
        if not exits.all():
            new = exits == 0
            tile, way = np.divmod(entered[new], 4)
            ahead = self.ghost_ways[tile]
            to = np.stack(np.divmod(goal[new], WIDE), axis=1) - np.divmod(LEAST, WIDE)
            away = ((self.where[ahead] - to[:, None]) ** 2).sum(axis=2)
            away = np.where(ahead >= 0, away, 10**6)
            away[np.arange(len(tile)), (way + 2) % 4] = 10**6 - 1
            exits[new] = self.exits[at[new]] = 1 + away.argmin(axis=1)
        return exits - 1

    def _move(
        self,
        look: Look,
        ghosts: dict[str, np.ndarray],
        frames: np.ndarray,
        pacman: np.ndarray,
        aims: np.ndarray,
        clock: np.ndarray | None,
        dots: np.ndarray | None,
    ) -> np.ndarray:
        """Moves the ghosts on by `frames` and returns the runs in which one met Pac-Man."""
        speeds, scatter, moves = look.speeds, look.scatter, look.out
        tile, part = ghosts["tile"], ghosts["part"]
        frames, here = frames[:, None], pacman[:, None]
        if "calm" in ghosts:
            moves = moves & (ghosts["calm"] <= 0)
            ghosts["calm"] -= frames
        slow = self.slow[tile]
        speed = np.where(slow, float(speeds[2]), float(speeds[1]))
        if clock is not None:
            phase = np.searchsorted(look.ends, clock, side="right")
            phase_after = np.searchsorted(look.ends, clock + frames[:, 0], side="right")
            scatter = np.repeat(phase_after[:, None] % 2 == 0, 4, axis=1)
        if dots is not None:
            hurry = np.where(dots <= speeds[5], speeds[3], 0)
            hurry = np.where(dots <= speeds[6], speeds[4], hurry)
            speed[:, 0] = np.where((hurry > 0) & ~slow[:, 0], hurry, speed[:, 0])
            scatter = np.broadcast_to(scatter, tile.shape).copy()
            scatter[:, 0] &= hurry == 0
        if clock is not None:
            turns = moves & (phase_after > phase)[:, None]
            if turns.any():
                # Told to turn back, a ghost does so at the next middle of a tile.
                left = (np.append(look.ends, 0)[phase] - clock)[:, None]
                middle = np.floor(part + left * speed * FULL_SPEED / 800 + 0.5)
                ghosts["back"] = np.where(turns, 1 + middle, ghosts["back"]).astype(int)
        part += np.where(moves, frames * speed * FULL_SPEED / 800, 0)
        met = tile == here
        # Inky's goal needs the tile Blinky ends on, so if Blinky crosses two he goes first.
        one_by_one = (part[:, 0] >= 2).any()
        for who in (slice(0, 1), slice(1, 4)) if one_by_one else (slice(0, 4),):
            while (go := part[:, who] >= 1).any():
                way = ghosts["exit"][:, who]
                if clock is not None:
                    back, before = ghosts["back"][:, who], ghosts["way"][:, who]
                    way = np.where(back == 1, (before + 2) % 4, way)
                    back -= go & (back > 0)
                    np.copyto(before, way, where=go)
                to = self.enter[tile[:, who] * 4 + way]
                np.copyto(tile[:, who], to, where=go)
                part[:, who] -= go
                goals = self._goals(scatter, aims, pacman, tile)[:, who]
                leave = self._leave(to * 4 + way, goals)
                np.copyto(ghosts["exit"][:, who], leave, where=go)
                met[:, who] |= tile[:, who] == here
        return (met & moves).any(axis=1)
