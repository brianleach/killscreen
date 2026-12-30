"""The maze_turns_actions_history view with early-turn buffer values appended.

The first `turns_actions_history_feature_count` values are the same as
`maze_turns_actions_history`. After them come four blocks, one for each way in the
maze_turns order: up, down, left, right. Each block has five values:

- whether the way is blocked at Pac-Man's tile;
- the distance to the next tile where it becomes open along Pac-Man's current heading,
  divided by `MAX_DISTANCE` (0 when the way is open or no opening is found);
- whether such an opening was found within `MAX_DISTANCE` tiles;
- whether Pac-Man reaches that opening alive along the straight path;
- the chance to live through turning into the way there and the next `AHEAD` tiles from
  that tile, using the existing best-turn and missed-turn forecast (0 when not reached).

For an open way the block is all zeros, matching the zeros that `maze_turns` already
reports for a blocked way. While play is stopped every new value is zero. New values go
only at the end, so a checkpoint trained on a shorter view can read the first values it
was trained on.
"""

from __future__ import annotations

import numpy as np

from killscreen.game import GameDef
from killscreen.pacman_ahead import (
    FRIGHTENED,
    LEFT,
    OF_VIEW,
    RIGHT,
    SPEEDS,
    VIEW_ORDER,
    _along,
    _from_level,
    phase_ends,
)
from killscreen.pacman_turns import OFF_SCREEN, PERCENT, Ghosts, Tree, turns_feature_count
from killscreen.pacman_turns_actions import (
    ACTIONS,
    CORNER,
    DESIRED,
    OVERRIDE,
    turns_actions_feature_count,
)
from killscreen.pacman_turns_actions_history import (
    HISTORY,
    STEP_FEATURES,
    TurnsActionsHistoryView,
    turns_actions_history_feature_count,
)
from killscreen.text import tile_position

BLOCK = 5
BLOCKED = 0
DISTANCE = 1
FOUND = 2
REACH_ALIVE = 3
CHANCE = 4
MAX_DISTANCE = 32
LEVEL_BUCKETS = 21
LEVEL_EXTRA = LEVEL_BUCKETS + 1
MAX_DOTS = 244


def buffer_feature_count(game: GameDef) -> int:
    del game
    return 4 * BLOCK


def turns_actions_history_buffer_feature_count(game: GameDef) -> int:
    return turns_actions_history_feature_count(game) + buffer_feature_count(game)


def buffer_level_feature_count(game: GameDef) -> int:
    return buffer_feature_count(game) + LEVEL_EXTRA


def turns_actions_history_buffer_level_feature_count(game: GameDef) -> int:
    return turns_actions_history_feature_count(game) + buffer_level_feature_count(game)


class TurnsActionsHistoryBufferView(TurnsActionsHistoryView):
    """`maze_turns_actions_history` and blocked-way early-turn-buffer values."""

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        base = super().observe(state, vram)
        return np.concatenate([base, self._buffer(state, vram)])

    def _buffer(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        out = np.zeros(buffer_feature_count(self.game), dtype=np.float32)
        if state["level_substate"] != 3 or state["death_flag"] or not state["dots_remaining"]:
            return out
        spec = self.game.text
        assert spec is not None
        x, y = state["pacman_x"], state["pacman_y"]
        start = self._tile(tile_position(self.game, x, y))
        facing = OF_VIEW[self.facing["pacman"]]
        level = state["level"]
        speeds, ends = _from_level(SPEEDS, level), phase_ends(level)
        tiles = np.frombuffer(vram, dtype=np.uint8)[self.cells]
        energizers = tiles == spec.energizer_tile
        dots = (tiles == spec.dot_tile) | energizers
        tile_frames = 8 / (speeds[0] * PERCENT)
        scared = FRIGHTENED[min(level, len(FRIGHTENED) - 1)] * 60
        first = np.empty(4)
        if facing >= 0:
            for to in range(4):
                if to % 2 == facing % 2:
                    first[to] = 8 - 8 * _along(to, x, y)
                else:
                    first[to] = 4 + abs((x if to % 2 == 0 else y) % 8 - 4)
                if self.mouth[start] and to in (LEFT, RIGHT):
                    first[to] = self._through_tunnel(start, to, x)
            first = first / (PERCENT * speeds[0])

        for way in VIEW_ORDER:
            slot = VIEW_ORDER.index(way) * BLOCK
            if self.ways[start, way] >= 0:
                continue
            out[slot + BLOCKED] = 1.0
            if facing < 0 or self.ways[start, facing] < 0:
                continue
            path, distance = self._next_opening(start, facing, way)
            if not path:
                continue
            out[slot + DISTANCE] = distance / MAX_DISTANCE
            out[slot + FOUND] = 1.0
            ghosts0, out_ghosts = self._ghosts(state, start, max(facing, 0))
            ghosts = Ghosts(*(np.copy(of) for of in ghosts0))
            clock = np.array([float(state["mode_timer"])])
            left = np.array([float(state["dots_remaining"])])
            alive = True
            for step, to in enumerate(path):
                if step == 0:
                    spent = np.array([first[facing]])
                    origin = start
                else:
                    prev = path[step - 1]
                    pause = int(dots[prev]) + 2 * int(energizers[prev])
                    wide = self.mouth[prev] and self.mouth[to]
                    spent = np.array([tile_frames * (OFF_SCREEN / 8 if wide else 1.0) + pause])
                    origin = prev
                met, clock = self._advance(
                    ghosts,
                    out_ghosts,
                    spent,
                    np.array([origin]),
                    np.array([to]),
                    self.aims[[origin * 4 + facing]],
                    clock,
                    left,
                    speeds,
                    ends,
                )
                if met[0]:
                    alive = False
                    break
                left = left - int(dots[to])
                if energizers[to]:
                    ghosts.calm[0, out_ghosts] = scared
            if not alive:
                continue
            out[slot + REACH_ALIVE] = 1.0
            turn_tile = path[-1]
            tree = self._tree(turn_tile, way)
            dots2 = dots.copy()
            dots2[path] = False
            food = dots2[tree.runs.tile] & tree.runs.fresh
            pause = int(dots[turn_tile]) + 2 * int(energizers[turn_tile])
            first_turn = np.zeros(4)
            next_tile = int(self.ways[turn_tile, way])
            wide = self.mouth[turn_tile] and self.mouth[next_tile]
            first_turn[way] = tile_frames * (OFF_SCREEN / 8 if wide else 1.0) + pause
            run_alive = self._play_from(
                state,
                tree,
                first_turn,
                ghosts,
                out_ghosts,
                food,
                energizers,
                float(clock[0]),
                float(left[0]),
            )
            chance = self._chances(tree, run_alive)
            out[slot + CHANCE] = float(chance[0]) if len(chance) else 0.0
        return out

    def _next_opening(self, start: int, facing: int, way: int) -> tuple[list[int], int]:
        """Tiles from `start` along `facing` to the first tile open in `way`."""
        tile, seen, path = start, {start}, []
        for distance in range(1, MAX_DISTANCE + 1):
            nxt = int(self.ways[tile, facing])
            if nxt < 0 or nxt in seen:
                break
            seen.add(nxt)
            path.append(nxt)
            tile = nxt
            if self.ways[tile, way] >= 0:
                return path, distance
        return [], 0

    def _play_from(
        self,
        state: dict[str, int],
        tree: Tree,
        first: np.ndarray,
        ghosts: Ghosts,
        out: np.ndarray,
        food: np.ndarray,
        energizers: np.ndarray,
        clock: float,
        left: float,
    ) -> np.ndarray:
        """Which parts of the tree's runs he gets to the end of alive, starting from `ghosts`."""
        runs, level = tree.runs, state["level"]
        speeds, ends = _from_level(SPEEDS, level), phase_ends(level)
        energizer = energizers[runs.tile] & food
        pause = food + 2 * energizer
        tile_frames = 8 / (speeds[0] * PERCENT)
        wide = self.mouth[tree.origin] & self.mouth[runs.tile]
        steps = np.where(wide, tile_frames * OFF_SCREEN / 8, tile_frames)
        aims = self.aims[tree.origin * 4 + runs.way]
        clock = np.array([float(clock)])
        left = np.array([float(left)])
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


class TurnsActionsHistoryBufferLevelView(TurnsActionsHistoryBufferView):
    """The buffer view plus a level bucket and the share of dots still on the board.

    The last 22 values are a one-hot over levels 1 to 20 and one bucket for level 21 and
    up, then `dots_remaining / 244`. Levels 1 to 20 share a maze and dot layout, and level
    21 has a sparser board; the bucket and dots tell the policy which timing table applies
    and how far through the board it is. Stopped play leaves them zero.
    """

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        base = super().observe(state, vram)
        extra = np.zeros(LEVEL_EXTRA, dtype=np.float32)
        if state["level_substate"] == 3 and not state["death_flag"] and state["dots_remaining"]:
            level = min(max(int(state["level"]), 0), LEVEL_BUCKETS - 1)
            extra[level] = 1.0
            dots = min(max(int(state["dots_remaining"]), 0), MAX_DOTS)
            extra[LEVEL_BUCKETS] = dots / MAX_DOTS
        return np.concatenate([base, extra])


ABLATION_MODES = ("mame", "zero")


def ablate_action_hidden(values: np.ndarray, game: GameDef, mode: str) -> np.ndarray:
    """Remove or replace the action fields that live MAME does not read.

    `mame` replaces the buffered desired direction with the played action, which is what
    KillscreenEnv falls back to when the game file has no `pacman_desired` field, and zeroes
    the pause and cornering fields. `zero` zeroes all three.
    """
    if mode not in ABLATION_MODES:
        raise ValueError(f"unknown ablation mode {mode!r}")
    out = np.array(values, dtype=np.float32, copy=True)
    base = turns_feature_count(game)
    played = base + DESIRED + ACTIONS
    pause = played + ACTIONS + OVERRIDE
    corner = pause + 1
    if mode == "mame":
        out[base : base + DESIRED] = out[played : played + ACTIONS]
    else:
        out[base : base + DESIRED] = 0.0
    out[pause] = 0.0
    out[corner : corner + CORNER] = 0.0
    hist = turns_actions_feature_count(game)
    for lag in range(HISTORY):
        at = hist + lag * STEP_FEATURES
        desired_at = at + 2 * ACTIONS
        played_at = at + ACTIONS
        if mode == "mame":
            out[desired_at : desired_at + DESIRED] = out[played_at : played_at + ACTIONS]
        else:
            out[desired_at : desired_at + DESIRED] = 0.0
    return out


def ablate_action_hidden_rows(values: np.ndarray, game: GameDef, mode: str) -> np.ndarray:
    """Row-wise `ablate_action_hidden` for a 2-D saved observation array."""
    if mode not in ABLATION_MODES:
        raise ValueError(f"unknown ablation mode {mode!r}")
    out = np.array(values, dtype=np.float32, copy=True)
    base = turns_feature_count(game)
    played = base + DESIRED + ACTIONS
    pause = played + ACTIONS + OVERRIDE
    corner = pause + 1
    if mode == "mame":
        out[:, base : base + DESIRED] = out[:, played : played + ACTIONS]
    else:
        out[:, base : base + DESIRED] = 0.0
    out[:, pause] = 0.0
    out[:, corner : corner + CORNER] = 0.0
    hist = turns_actions_feature_count(game)
    for lag in range(HISTORY):
        at = hist + lag * STEP_FEATURES
        desired_at = at + 2 * ACTIONS
        played_at = at + ACTIONS
        if mode == "mame":
            out[:, desired_at : desired_at + DESIRED] = out[:, played_at : played_at + ACTIONS]
        else:
            out[:, desired_at : desired_at + DESIRED] = 0.0
    return out


class TurnsActionsHistoryBufferMameView(TurnsActionsHistoryBufferView):
    """The buffer view with desired/pause/corner replaced as live MAME currently sees them."""

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        return ablate_action_hidden(super().observe(state, vram), self.game, "mame")


class TurnsActionsHistoryBufferZeroView(TurnsActionsHistoryBufferView):
    """The buffer view with desired, pause and corner all zeroed."""

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        return ablate_action_hidden(super().observe(state, vram), self.game, "zero")


GRID_CHANNELS = 4


def grid_shape(game: GameDef) -> tuple[int, int, int]:
    spec = game.text
    assert spec is not None
    return GRID_CHANNELS, spec.grid_height, spec.grid_width


def grid_feature_count(game: GameDef) -> int:
    channels, height, width = grid_shape(game)
    return channels * height * width


def turns_actions_history_buffer_grid_feature_count(game: GameDef) -> int:
    return turns_actions_history_buffer_feature_count(game) + grid_feature_count(game)


class TurnsActionsHistoryBufferGridView(TurnsActionsHistoryBufferView):
    """The buffer view plus four 31x28 planes: walls, dots, Pac-Man and ghosts.

    The first `turns_actions_history_buffer_feature_count` values are unchanged. The
    planes are flattened row-major after them. Ghost plane values are 2 alive, 3
    frightened and 4 eyes or in the house.
    """

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        base = super().observe(state, vram)
        spec = self.game.text
        assert spec is not None
        channels, height, width = grid_shape(self.game)
        grid = np.zeros((channels, height, width), dtype=np.float32)
        grid[0] = 1.0
        cols, rows = self.where[:, 0], self.where[:, 1]
        grid[0, rows, cols] = 0.0
        tiles = np.frombuffer(vram, dtype=np.uint8)[self.cells]
        grid[1, rows[tiles == spec.dot_tile], cols[tiles == spec.dot_tile]] = 1.0
        grid[1, rows[tiles == spec.energizer_tile], cols[tiles == spec.energizer_tile]] = 2.0
        if state["level_substate"] == 3 and not state["death_flag"]:
            start = self._tile(tile_position(self.game, state["pacman_x"], state["pacman_y"]))
            col, row = self.where[start]
            grid[2, row, col] = 1.0
            for ghost in self.game.ghosts:
                x = state.get(f"{ghost.name}_x")
                y = state.get(f"{ghost.name}_y")
                if x is None or y is None:
                    continue
                at = self._tile(tile_position(self.game, x, y))
                col, row = self.where[at]
                status = int(state.get(f"{ghost.name}_state", 0))
                value = 2.0 if status == 0 else 4.0
                if state.get(f"{ghost.name}_frightened", 0):
                    value = 3.0
                grid[3, row, col] = max(grid[3, row, col], value)
        return np.concatenate([base, grid.ravel()])


SEARCH_SCALAR_DIM = 130


def turns_actions_history_buffer_search_feature_count(game: GameDef) -> int:
    return turns_actions_history_buffer_grid_feature_count(game) + SEARCH_SCALAR_DIM


class TurnsActionsHistoryBufferSearchView(TurnsActionsHistoryBufferGridView):
    """Grid view prefix for the simulator-only Rust search feature mode.

    SimPacmanEnv appends the Rust scalar block after this view's grid values. The observation
    therefore has 3772 grid values followed by 130 Rust-computed scalars.
    """
