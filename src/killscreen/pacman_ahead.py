"""How each way out of Pac-Man's tile holds up if the ghosts keep to their own rules.

The maze view says which tiles Pac-Man reaches before any ghost could. This one plays every
way he can run for the next AHEAD tiles, without turning back, against ghosts that steer as
the original's do: the target tile of each, the order they prefer ways in, their speeds, and
the clock that sends them to their corners and turns them round. Ghosts in the house and
frightened ones stay where they are; frightened ones are dangerous again when the time is up.

Ways here are numbered in the ghosts' order of preference: up, left, down, right.
"""

from __future__ import annotations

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
# The game's own table raises the counts after level 5 (50 and 25 on levels 6 to 8, up to 120
# and 60 from level 19) and slows Pac-Man to 90 from level 21. This one stops at level 5,
# and the nets were trained and tested with it, so change it only when they are trained again.
SPEEDS = {
    0: (80, 75, 40, 80, 85, 20, 10),
    1: (90, 85, 45, 90, 95, 30, 15),
    2: (90, 85, 45, 90, 95, 40, 20),
    4: (100, 95, 50, 100, 105, 40, 20),
}
# Seconds ghosts stay frightened, by level; the last holds from there on, where the game has 0
# from level 19.
FRIGHTENED = (6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1, 0, 1)
# Seconds of scatter and chase in turn, from this level.
PHASES = {
    0: (7, 20, 7, 20, 5, 20, 5),
    1: (7, 20, 7, 20, 5, 1033, 1 / 60),
    4: (5, 20, 5, 20, 5, 1037, 1 / 60),
}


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

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        seen = super().observe(state, vram)
        more = np.zeros(4 * EACH + 2, dtype=np.float32)
        playing = state["level_substate"] == 3 and not state["death_flag"]
        if playing and state["dots_remaining"]:
            more[: 4 * EACH] = self._runs(state, vram)[VIEW_ORDER].reshape(-1)
            ends = np.append(phase_ends(state["level"]), 1e9)
            phase = int(np.searchsorted(ends, state["mode_timer"], side="right"))
            more[-2:] = phase % 2 == 0, min(ends[phase] - state["mode_timer"], 600) / 600
        return np.concatenate([seen, more])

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
        way = np.flatnonzero(self.ways[start] >= 0)
        facing = OF_VIEW[self.facing["pacman"]]
        first = np.empty(4)
        for to in range(4):
            if to % 2 == facing % 2:
                first[to] = 8 - 8 * _along(to, x, y)
            else:  # he has to reach the middle of the tile before he can turn
                first[to] = 4 + abs((x if to % 2 == 0 else y) % 8 - 4)
        first = np.maximum(first, 1) / (FULL_SPEED * speeds[0] / 100)

        count = len(way)
        begun = way.copy()
        pacman = np.full(count, start)
        ghosts = self._ghosts(state, count, max(facing, 0), start, ends)
        clock = np.full(count, float(state["mode_timer"]))
        left = np.full(count, float(state["dots_remaining"]))
        worth, share = np.zeros(count), np.ones(count)
        been = np.full((count, AHEAD), -1)
        found = np.zeros((4, EACH))
        for step in range(AHEAD):
            pacman = self.ways[pacman, way]
            frames = first[begun] if step == 0 else np.full(len(way), tile_frames)
            fresh = ~(been[:, :step] == pacman[:, None]).any(axis=1)
            food, energizer = dots[pacman] & fresh, energizers[pacman] & fresh
            frames = frames + food + 2 * energizer  # he stops for a moment to eat
            been[:, step] = pacman
            alive = ~self._move(ghosts, frames, pacman, way, clock, ends, left, speeds)
            clock = clock + np.where((ghosts["calm"] > 0).any(axis=1), 0, frames)
            left = left - food
            worth = worth + food * (1 - step / 48)
            if energizer.any():
                scared = FRIGHTENED[min(level, len(FRIGHTENED) - 1)] * 60
                out, calm = ghosts["out"][energizer], ghosts["calm"][energizer]
                ghosts["calm"][energizer] = np.where(out, scared, calm)
            np.maximum.at(found[:, 2], begun[alive], (step + 1) / AHEAD)
            if step == AHEAD // 2 - 1:
                np.add.at(found[:, 0], begun[alive], share[alive])
            if step == AHEAD - 1:
                np.add.at(found[:, 1], begun[alive], share[alive])
                np.maximum.at(found[:, 3], begun[alive], worth[alive] / AHEAD)
                break
            # Every way on but back, each a run of its own.
            options = self.ways[pacman] >= 0
            options[np.arange(len(way)), (way + 2) % 4] = False
            options[~alive] = False
            share = share / np.maximum(options.sum(axis=1), 1)
            run, way = np.nonzero(options)
            begun, pacman, clock, left = begun[run], pacman[run], clock[run], left[run]
            worth, share, been = worth[run], share[run], been[run]
            ghosts = {name: values[run] for name, values in ghosts.items()}
        return found

    def _ghosts(
        self, state: dict[str, int], count: int, facing: int, start: int, ends: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Each ghost, `count` times over: its tile, the way it entered it, the part of it
        crossed, whether it is out, the frames it stays harmless, the way it will leave, and in
        how many tiles it turns back (0: it does not)."""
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
            rows.append((self._tile(at), way, _along(way, x, y), out, calm))
        names = ("tile", "way", "part", "out", "calm")
        ghosts = {
            name: np.tile(np.array(values), (count, 1))
            for name, values in zip(names, zip(*rows, strict=True), strict=True)
        }
        ghosts["back"] = np.zeros((count, len(rows)), dtype=np.int64)
        ghosts["exit"] = np.zeros((count, len(rows)), dtype=np.int64)
        scatter = np.full(count, np.searchsorted(ends, state["mode_timer"], side="right") % 2 == 0)
        pacman, pacman_way = np.full(count, start), np.full(count, facing)
        for who in range(len(rows)):
            tile, way = ghosts["tile"][:, who], ghosts["way"][:, who]
            goal = self._goal(who, scatter, pacman, pacman_way, ghosts["tile"][:, 0], tile)
            ghosts["exit"][:, who] = self._leave(tile, way, goal)
        return ghosts

    def _goal(
        self,
        who: int,
        scatter: np.ndarray,
        pacman: np.ndarray,
        way: np.ndarray,
        blinky: np.ndarray,
        tile: np.ndarray,
    ) -> np.ndarray:
        """The (column, row) that ghost number `who`, on `tile`, makes for."""
        goal = self.where[pacman]
        if who in (1, 2):
            # The original adds the same number of columns to the left when he faces up.
            far = 4 if who == 1 else 2
            goal = goal + far * STEP[way] + np.where(way[:, None] == UP, far * STEP[LEFT], 0)
            if who == 2:
                goal = 2 * goal - self.where[blinky]
        elif who == 3:
            away = ((self.where[tile] - goal) ** 2).sum(axis=1) > 64
            goal = np.where(away[:, None], goal, CORNERS[3])
        return np.where(scatter[:, None], CORNERS[who], goal)

    def _leave(self, tile: np.ndarray, way: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """The way a ghost that entered `tile` going `way` leaves it. Back only if it must."""
        ahead = self.ghost_ways[tile]
        away = ((self.where[ahead] - goal[:, None]) ** 2).sum(axis=2)
        away = np.where(ahead >= 0, away, 10**6)
        away[np.arange(len(tile)), (way + 2) % 4] = 10**6 - 1
        return away.argmin(axis=1)

    def _move(
        self,
        ghosts: dict[str, np.ndarray],
        frames: np.ndarray,
        pacman: np.ndarray,
        pacman_way: np.ndarray,
        clock: np.ndarray,
        ends: np.ndarray,
        dots: np.ndarray,
        speeds: tuple,
    ) -> np.ndarray:
        """Moves the ghosts on by `frames` and returns the runs in which one met Pac-Man."""
        met = np.zeros(len(pacman), dtype=bool)
        phase = np.searchsorted(ends, clock, side="right")
        phase_after = np.searchsorted(ends, clock + frames, side="right")
        until_change = np.append(ends, 0)[phase] - clock
        for who in range(ghosts["tile"].shape[1]):
            tile, part, back = (ghosts[name][:, who] for name in ("tile", "part", "back"))
            moves = ghosts["out"][:, who] & (ghosts["calm"][:, who] <= 0)
            slow = self.slow[tile]
            speed = np.where(slow, speeds[2], speeds[1]).astype(float)
            scatter = phase_after % 2 == 0
            if who == 0:
                hurry = np.where(dots <= speeds[6], speeds[4], 0)
                hurry = np.where((hurry == 0) & (dots <= speeds[5]), speeds[3], hurry)
                speed = np.where((hurry > 0) & ~slow, hurry, speed)
                scatter = scatter & (hurry == 0)

            def tiles(time: np.ndarray, speed: np.ndarray = speed) -> np.ndarray:
                return time * speed * FULL_SPEED / 800

            # Told to turn back, a ghost does so at the next middle of a tile.
            turns = moves & (phase_after > phase)
            back[:] = np.where(turns, 1 + np.floor(part + tiles(until_change) + 0.5), back)
            part += np.where(moves, tiles(frames), 0)
            met |= moves & (tile == pacman)
            for _ in range(2):
                go = np.flatnonzero(moves & (part >= 1))
                if not len(go):
                    break
                turned = (ghosts["way"][go, who] + 2) % 4
                way = np.where(back[go] == 1, turned, ghosts["exit"][go, who])
                to = self.ghost_ways[tile[go], way]
                to = np.where(to < 0, tile[go], to)
                back[go] = np.maximum(back[go] - 1, 0)
                part[go] -= 1
                tile[go] = to
                ghosts["way"][go, who] = way
                goal = self._goal(
                    who, scatter[go], pacman[go], pacman_way[go], ghosts["tile"][go, 0], to
                )
                ghosts["exit"][go, who] = self._leave(to, way, goal)
                met[go] |= to == pacman[go]
        ghosts["calm"] -= frames[:, None]
        return met
