"""The ahead view with the ghosts' turns made when the game makes them, and turns he may miss.

At the middle of a tile a ghost settles how it will leave the next one, and two or three frames
later its eyes show it. So this view moves ghosts from middle to middle, starts them with the way
their eyes show, and works out by the rules only the turns that are not on the screen yet.

A quarter of the actions are not read, so one wanted turn in eight is missed where he can run
on. For each way this view adds the chance to live to the end of the best run when that happens.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from killscreen.features import JUMP, feature_count
from killscreen.game import GameDef
from killscreen.pacman_ahead import (
    AHEAD,
    DOWN,
    FRIGHTENED,
    LEFT,
    OF_VIEW,
    RIGHT,
    SPEEDS,
    UP,
    VIEW_ORDER,
    AheadView,
    Runs,
    _along,
    _from_level,
    phase_ends,
)
from killscreen.text import tile_position

# Values for each way, then the way each ghost's eyes show, then two about the clock.
EACH = 6
# The ways here as the maze view numbers them.
TO_VIEW = (1, 3, 2, 4)
# The ways in the order of the ghost pictures, and the first of those pictures.
EYES, FIRST_PICTURE = (RIGHT, DOWN, LEFT, UP), 32
# The eyes follow the decision by up to this many pixels.
LATE = 3
# Share of wanted turns that were missed, by the pixels left in the tile (0 to 8) when the turn
# was first wanted: 7,700 turns in 100 games at the usual 4 frames a step and 0.25 sticky actions.
MISSED = (1.0, 1.0, 0.33, 0.23, 0.22, 0.21, 0.13, 0.055, 0.055)
MISS = 0.12
# Pixels per frame at one percent of full speed: the ahead view's figure is a hundredth higher.
PERCENT = 1 / 80
TUNNEL, WIDTH = 14, 28
# From where on a ghost counts as on the next tile, by way. That edge is four pixels past the middle
# going left or down and five going up or right; half a pixel less, as the game keeps whole ones.
HALF_WAY = np.array([4.5, 3.5, 3.5, 4.5]) / 8
# Between the two mouths of the tunnel the lane runs on off the screen, for this many pixels from
# middle to middle, and ghosts are slow only on the five tiles before each mouth.
OFF_SCREEN = 40
SLOW_TILES = 5
# A quarter of the turns back come a step late, which costs two: one on and one back again.
BACK_LATE, LATE_FRAMES = 0.25, 8


def turns_feature_count(game: GameDef) -> int:
    return feature_count(game) + 4 * EACH + 4 * len(game.ghosts) + 2


class Tree(NamedTuple):
    """The runs from one tile, and for each part of a run where the parts after it are: straight
    on, then the turns. The number of parts stands for "none"."""

    runs: Runs
    origin: np.ndarray  # the tile he leaves
    straight: np.ndarray
    turns: np.ndarray  # (parts, 2)


class Ghosts(NamedTuple):
    """As (runs, ghosts). Each is on its way from the middle of `tile` to that of `next`."""

    tile: np.ndarray
    next: np.ndarray
    way: np.ndarray
    out: np.ndarray  # how it will leave `next`
    part: np.ndarray  # of the way between the two middles
    back: np.ndarray  # in how many middles it turns back (0: it does not)
    calm: np.ndarray  # the frames it stays harmless


class TurnsView(AheadView):
    """The maze view with the ghosts' headings and reach from their eyes, then for up, down, left
    and right: the share of runs alive half way and at the end, how far the longest got, the most
    dots a surviving one ate, and the chance to live to the end if he takes this way now, and if
    he only tries to; the way each ghost's eyes show; then whether the ghosts scatter, and the
    time until that changes. The runs and the clock are zeros while play is stopped."""

    def _build(self, vram: bytes) -> None:
        super()._build(vram)
        self.trees: dict[tuple[int, int | None], Tree] = {}
        self.names = tuple(ghost.name for ghost in self.game.ghosts)
        col, row = self.where.T
        self.slow = (row == TUNNEL) & ((col < SLOW_TILES) | (col >= WIDTH - SLOW_TILES))
        self.mouth = (row == TUNNEL) & ((col == 0) | (col == WIDTH - 1))

    def _eyes(self, state: dict[str, int], name: str) -> int:
        """The way a ghost's eyes show, or -1 for a blue one."""
        # While an energizer works the pictures of Blinky and Pac-Man change places.
        for slot in (name, "pacman") if name == "blinky" else (name,):
            picture = (state[f"{slot}_sprite"] >> 2) - FIRST_PICTURE
            if 0 <= picture < 2 * len(EYES):
                return EYES[picture // 2]
        return -1

    def _follow(self, state: dict[str, int]) -> None:
        before = self.before
        super()._follow(state)
        self.eyes = {name: self._eyes(state, name) for name in self.names}
        self.leaving: dict[str, int] = {}
        for name in self.names:
            way, out = self._course(state, before, name)
            self.facing[name] = TO_VIEW[way] if way >= 0 else 0
            self.leaving[name] = out

    def _course(
        self, state: dict[str, int], before: dict[str, int] | None, name: str
    ) -> tuple[int, int]:
        """The way a ghost goes, and the one its eyes show for the next middle: -1 while they do
        not show it yet."""
        x, y, eyes = state[f"{name}_x"], state[f"{name}_y"], self.eyes[name]
        off = (x & 7) - 4, (y & 7) - 4
        if off == (0, 0):
            return (eyes if eyes >= 0 else OF_VIEW[self.facing[name]]), -1
        axis = int(abs(off[1]) > abs(off[0]))
        ways = ((RIGHT, LEFT), (UP, DOWN))[axis]
        moved = 0
        if before is not None:
            moved = (x, y)[axis] - before[f"{name}_{'xy'[axis]}"]
        if moved and abs(moved) <= JUMP:
            way = ways[moved > 0]
        else:
            # Not seen moving: eyes along the lane show the way, others a turn at the middle ahead.
            way = eyes if eyes in ways else ways[off[axis] < 0]
        past = off[axis] if way in (LEFT, DOWN) else -off[axis]
        if eyes == (way + 2) % 4 or (eyes == way and 0 <= past <= LATE):
            return way, -1
        return way, eyes if past < 0 or past >= LATE else -1

    def _ghost_reach(self, name: str, at: tuple[int, int]) -> np.ndarray:
        tile, way, out = self._tile(at), self.facing[name], self.leaving[name]
        to = self.ways[tile, out] if out >= 0 else -1
        if to < 0 or _past(OF_VIEW[way], self.now[f"{name}_x"], self.now[f"{name}_y"]) >= 0:
            return self._reach(tile, way, turns_back=False)
        known = self._reach(int(to), TO_VIEW[out], turns_back=False) + 1
        known[tile] = 0
        return known

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        self.now = state
        return super().observe(state, vram)

    def _more(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        eyes = [float(self.eyes[name] == way) for name in self.names for way in VIEW_ORDER]
        ways, clock = np.zeros(4 * EACH), np.zeros(2)
        if state["level_substate"] == 3 and not state["death_flag"] and state["dots_remaining"]:
            ways = self._runs(state, vram)[VIEW_ORDER].reshape(-1)
            clock = self._clock(state)
        return np.concatenate([ways, eyes, clock]).astype(np.float32)

    def _runs(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        spec = self.game.text
        assert spec is not None
        speeds = _from_level(SPEEDS, state["level"])
        tiles = np.frombuffer(vram, dtype=np.uint8)[self.cells]
        energizers = tiles == spec.energizer_tile
        dots = (tiles == spec.dot_tile) | energizers
        x, y = state["pacman_x"], state["pacman_y"]
        start = self._tile(tile_position(self.game, x, y))
        facing = OF_VIEW[self.facing["pacman"]]
        first = np.empty(4)
        for to in range(4):
            if facing >= 0 and to % 2 == facing % 2:
                first[to] = 8 - 8 * _along(to, x, y)
            else:  # he has to reach the middle of the tile before he can turn
                first[to] = 4 + abs((x if to % 2 == 0 else y) % 8 - 4)
            if self.mouth[start] and to in (LEFT, RIGHT):
                first[to] = self._through_tunnel(start, to, x)
        first = first / (PERCENT * speeds[0])

        ghosts, out = self._ghosts(state, start, max(facing, 0))
        found = np.zeros((4, EACH))
        tree = self._tree(start, None)
        runs = tree.runs
        food = dots[runs.tile] & runs.fresh
        alive = self._play(state, tree, first, ghosts, out, food, energizers)
        half, full = runs.steps[AHEAD // 2 - 1], runs.steps[-1]
        for column, part in ((0, half), (1, full)):
            np.add.at(found[:, column], runs.begun[part], runs.share[part] * alive[part])
        length = np.repeat(np.arange(1, AHEAD + 1), [s.stop - s.start for s in runs.steps])
        np.maximum.at(found[:, 2], runs.begun, length * alive / AHEAD)
        ends = alive[full]
        worth = food[runs.path[:, ends]] * (1 - np.arange(AHEAD) / 48)[:, None]
        np.maximum.at(found[:, 3], runs.begun[full][ends], worth.sum(axis=0) / AHEAD)

        taken = found[:, 4]
        taken[runs.begun[runs.steps[0]]] = self._chances(tree, alive)
        found[:, 5] = taken
        if facing >= 0:
            back = (facing + 2) % 4
            if self.ways[start, facing] >= 0:
                left = int(8 - 8 * _along(facing, x, y))
                sides = [way for way in range(4) if way % 2 != facing % 2]
                sides = [way for way in sides if self.ways[start, way] >= 0]
                found[sides, 5] += MISSED[left] * (taken[facing] - taken[sides])
            if taken[back] > 0:
                tree = self._tree(start, back)
                food = dots[tree.runs.tile] & tree.runs.fresh
                alive = self._play(state, tree, first + LATE_FRAMES, ghosts, out, food, energizers)
                found[back, 5] += BACK_LATE * (self._chances(tree, alive)[0] - taken[back])
        return found

    def _through_tunnel(self, mouth: int, to: int, x: int) -> int:
        """Pixels from `x`, at a mouth of the tunnel or off the screen, to the next tile."""
        edge = self.where[mouth, 0] * 8 + 16  # of the mouth's tile; x grows to the left
        if to == LEFT:
            return (edge + 8 - x) % 256 + (OFF_SCREEN - 8 if edge > 128 else 0)
        return (x - edge) % 256 + 1 + (OFF_SCREEN - 8 if edge < 128 else 0)

    def _tree(self, start: int, only: int | None) -> Tree:
        """The runs from `start`, or those that begin with the way `only`."""
        if (start, only) in self.trees:
            return self.trees[start, only]
        ways = self.ways[start].copy()
        if only is not None:
            self.ways[start, np.arange(4) != only] = -1
        try:
            runs = self._runs_from(start)
        finally:
            self.ways[start] = ways
        count = len(runs.tile)
        origin = np.full(count, start)
        straight, turns = np.full(count, count), np.full((count, 2), count)
        for before, part in zip(runs.steps, runs.steps[1:], strict=False):
            parent = runs.parent[part] + before.start
            origin[part] = runs.tile[parent]
            for at, of in zip(range(part.start, part.stop), parent.tolist(), strict=True):
                if runs.way[at] == runs.way[of]:
                    straight[of] = at
                else:
                    turns[of, int(turns[of, 0] < count)] = at
        self.trees[start, only] = Tree(runs, origin, straight, turns)
        return self.trees[start, only]

    def _chances(self, tree: Tree, alive: np.ndarray) -> np.ndarray:
        """The chance to live to the end after each first tile, taking the best way at every
        tile, when some of the turns are missed."""
        chance = np.append(alive.astype(float), 0.0)
        for part in reversed(tree.runs.steps[:-1]):
            on, turned = chance[tree.straight[part]], chance[tree.turns[part]]
            miss = np.where(tree.straight[part] < len(alive), MISS, 0.0)
            turned = turned.max(axis=1)
            chance[part] *= np.maximum(on, turned + miss * (on - turned))
        return chance[tree.runs.steps[0]]

    def _ghosts(self, state: dict[str, int], pacman: int, facing: int) -> tuple[Ghosts, np.ndarray]:
        """The ghosts as one run of four, and which of them are out."""
        spec = self.game.text
        assert spec is not None
        rows = []
        speeds, ends = _from_level(SPEEDS, state["level"]), phase_ends(state["level"])
        phase = np.searchsorted(ends, state["mode_timer"], side="right")
        # Pixels a ghost has gone since the clock last turned them round.
        since = (state["mode_timer"] - ends[phase - 1]) * speeds[1] * PERCENT if phase else np.inf
        for name in self.names:
            x, y = state[f"{name}_x"], state[f"{name}_y"]
            at = tile_position(self.game, x, y)
            home = at not in self.number and (0 <= at[0] < spec.grid_width or at[1] < 0)
            way = max(OF_VIEW[self.facing[name]], 0)
            tile, past = self._tile(at), _past(way, x, y)
            ahead = self.ways[tile, way] if past >= 0 else tile
            behind = tile if past >= 0 else self.ways[tile, (way + 2) % 4]
            calm = state["energizer_timer"] / 2 if state[f"{name}_frightened"] else 0.0
            out = state[f"{name}_state"] == 0 and not home
            part = (past % 8) / 8
            if self.mouth[tile] and not 16 <= x < 240 and way in (LEFT, RIGHT):
                # Off the screen, on the way from one mouth to the other.
                near, far = self._tile((0, TUNNEL)), self._tile((WIDTH - 1, TUNNEL))
                behind, ahead = (far, near) if way == LEFT else (near, far)
                part = ((x - 236 if way == LEFT else 20 - x) % 256) / OFF_SCREEN
            rows.append(
                (
                    out,
                    behind if behind >= 0 else tile,
                    ahead if ahead >= 0 else tile,
                    way,
                    self.leaving[name],
                    part,
                    int(since < past % 8),
                    calm,
                )
            )
        columns = (np.array(of) for of in zip(*rows, strict=True))
        out, tile, ahead, way, leaving, part, back, calm = columns
        blinky = np.where(part >= HALF_WAY[way], ahead, tile)[None]
        goals = self._goals(phase % 2 == 0, self.aims[[pacman * 4 + facing]], pacman, blinky)
        ruled = self._leave(ahead[None] * 4 + way[None], goals)[0]
        shown = (leaving >= 0) & (self.ways[ahead, leaving] >= 0)
        leaving = np.where(shown, leaving, ruled)
        ghosts = Ghosts(tile, ahead, way, leaving, part, back, calm)
        return Ghosts(*(of[None] for of in ghosts)), out

    def _play(
        self,
        state: dict[str, int],
        tree: Tree,
        first: np.ndarray,
        ghosts: Ghosts,
        out: np.ndarray,
        food: np.ndarray,
        energizers: np.ndarray,
    ) -> np.ndarray:
        """Which parts of the runs he gets to the end of alive."""
        runs, level = tree.runs, state["level"]
        speeds, ends = _from_level(SPEEDS, level), phase_ends(level)
        energizer = energizers[runs.tile] & food
        # He stops for a moment to eat, once he is on the tile.
        pause = food + 2 * energizer
        tile_frames = 8 / (speeds[0] * PERCENT)
        wide = self.mouth[tree.origin] & self.mouth[runs.tile]
        steps = np.where(wide, tile_frames * OFF_SCREEN / 8, tile_frames)
        aims = self.aims[tree.origin * 4 + runs.way]
        clock, left = np.array([float(state["mode_timer"])]), np.array([state["dots_remaining"]])
        scared = FRIGHTENED[min(level, len(FRIGHTENED) - 1)] * 60
        alive = np.zeros(len(runs.tile), dtype=bool)
        so_far = np.ones(1, dtype=bool)
        spent, last = first[runs.begun[runs.steps[0]]], None
        for part in runs.steps:
            parent = runs.parent[part]
            if last is not None:
                spent = steps[part] + pause[last][parent]
            ghosts = Ghosts(*(of.take(parent, axis=0) for of in ghosts))
            clock, left = clock[parent], left[parent]
            met, clock = self._advance(
                ghosts,
                out,
                spent,
                tree.origin[part],
                runs.tile[part],
                aims[part],
                clock,
                left,
                speeds,
                ends,
            )
            so_far = so_far[parent] & ~met
            if not so_far.any():
                break
            alive[part] = so_far
            left = left - food[part]
            ghosts.calm[energizer[part][:, None] & out] = scared
            last = part
        return alive

    def _advance(
        self,
        ghosts: Ghosts,
        out: np.ndarray,
        frames: np.ndarray,
        pacman: np.ndarray,
        to: np.ndarray,
        aims: np.ndarray,
        clock: np.ndarray,
        dots: np.ndarray,
        speeds: tuple,
        ends: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Moves the ghosts on while he crosses `pacman` and enters `to`. Returns the runs in which
        one met him, and their clocks."""
        tile, ahead, way, leave, part, back, calm = ghosts
        here = pacman[:, None]
        moves = out & (calm <= 0)
        stopped = (calm > 0).any(axis=1)
        calm -= frames[:, None]
        at = _tiles(ghosts)
        met = at == here
        off_screen = self.mouth[tile] & self.mouth[ahead]
        slow = self.slow[at] & ~off_screen
        speed = np.where(slow, float(speeds[2]), float(speeds[1]))
        phase = np.searchsorted(ends, clock, side="right")
        after = clock + np.where(stopped, 0, frames)
        phase_after = np.searchsorted(ends, after, side="right")
        scatter = np.repeat(phase_after[:, None] % 2 == 0, 4, axis=1)
        # Blinky hurries once few dots are left, but not before Clyde has come out.
        hurry = np.where(dots <= speeds[5], speeds[3], 0) * out[3]
        hurry = np.where(dots <= speeds[6], speeds[4], hurry) * out[3]
        speed[:, 0] = np.where((hurry > 0) & ~slow[:, 0], hurry, speed[:, 0])
        scatter[:, 0] &= hurry == 0
        gone = speed * PERCENT / np.where(off_screen, OFF_SCREEN, 8)
        turned = phase_after > phase
        if turned.any():
            # Told to turn back, a ghost does so at the next middle.
            until = (np.append(ends, 0)[phase] - clock)[:, None]
            told = moves & turned[:, None]
            np.copyto(back, 1 + (part + until * gone).astype(int), where=told)
        part += np.where(moves, frames[:, None] * gone, 0)
        while (go := part >= 1).any():
            met |= go & (ahead == here)
            np.copyto(way, np.where(back == 1, (way + 2) % 4, leave), where=go)
            to_next = np.where(back == 1, tile, self.enter[ahead * 4 + way])
            back -= go & (back > 0)
            np.copyto(tile, ahead, where=go)
            np.copyto(ahead, to_next, where=go)
            part -= go
            goals = self._goals(scatter, aims, pacman, _tiles(ghosts))
            np.copyto(leave, self._leave(ahead * 4 + way, goals), where=go)
        at = _tiles(ghosts)
        met |= (at == here) | (at == to[:, None])
        return (met & moves).any(axis=1), after


def _tiles(ghosts: Ghosts) -> np.ndarray:
    return np.where(ghosts.part >= HALF_WAY[ghosts.way], ghosts.next, ghosts.tile)


def _past(way: int, x: int, y: int) -> int:
    """Pixels past the middle of its tile that someone at (x, y) is, going `way`."""
    return (4 - (y & 7), (x & 7) - 4, (y & 7) - 4, 4 - (x & 7))[way]
