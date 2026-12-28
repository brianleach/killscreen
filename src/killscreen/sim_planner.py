"""Route-guided recovery planner backed by the clean-room Pac-Man simulator.

The planner keeps a lightweight exact model of Pac-Man's pixel movement so it can follow
tile paths inside cloned ``killscreen_sim`` states without calling ``state()`` at every
rollout step. A recorded route supplies a strong candidate suffix; random dot-seeking paths
provide alternatives, and each candidate is scored by Monte Carlo rollouts that model the
env's sticky actions. The best first move is played and the planner replans every step by
default.

Board and route paths are runtime arguments. No real maze board, route data, or state dump
is committed; tests use synthetic boards and temporary synthetic routes.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

ACTIONS = ("noop", "up", "down", "left", "right")
ACTION_INDEX = {name: index for index, name in enumerate(ACTIONS)}
DIRECTIONS = {"up": (0, -1), "down": (0, 1), "left": (1, 0), "right": (-1, 0)}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
BACK = OPPOSITE
ACTION_DIRECTION: list[str | None] = [None, "Up", "Down", "Left", "Right"]
DIRECTION_OPPOSITE = {"Up": "Down", "Down": "Up", "Left": "Right", "Right": "Left"}
PIXEL_DIRECTIONS = {"Up": (0, -1), "Down": (0, 1), "Left": (1, 0), "Right": (-1, 0)}
_COORD_PATTERN = re.compile(r'"x":(\d+),"y":(\d+)')

# Features and weights for matching a live state to the nearest recorded route state.
FEATURE_KEYS = (
    ("pacman_x", 1.0),
    ("pacman_y", 1.0),
    ("blinky_x", 0.5),
    ("blinky_y", 0.5),
    ("pinky_x", 0.5),
    ("pinky_y", 0.5),
    ("inky_x", 0.5),
    ("inky_y", 0.5),
    ("clyde_x", 0.5),
    ("clyde_y", 0.5),
    ("dots_eaten", 4.0),
    ("mode_timer", 0.1),
    ("blinky_state", 2.0),
    ("pinky_state", 2.0),
    ("inky_state", 2.0),
    ("clyde_state", 2.0),
    ("blinky_frightened", 2.0),
    ("pinky_frightened", 2.0),
    ("inky_frightened", 2.0),
    ("clyde_frightened", 2.0),
)


class MazeGraph:
    """Walkable tile graph built from a runtime board dictionary."""

    def __init__(self, board: dict[str, Any]) -> None:
        self.board = board
        self.width = int(board["width"])
        self.height = int(board["height"])
        self.tiles = list(board["tiles"])
        self.tile_x_offset = int(board.get("tile_x_offset", 0))
        self.tile_y_offset = int(board.get("tile_y_offset", 0))
        self.tunnel = board.get("tunnel")
        self.floor = {
            i for i, tile in enumerate(self.tiles) if tile in ("floor", "dot", "energizer")
        }
        self.dots = {i for i, tile in enumerate(self.tiles) if tile in ("dot", "energizer")}
        self.energizers = {i for i, tile in enumerate(self.tiles) if tile == "energizer"}
        self.next: dict[int, dict[str, int]] = {}
        self.edge_move: dict[int, dict[int, str]] = {}
        self._dist_cache: dict[int, dict[int, int]] = {}
        for index in self.floor:
            row, col = divmod(index, self.width)
            moves: dict[str, int] = {}
            reverse: dict[int, str] = {}
            for name, (dc, dr) in DIRECTIONS.items():
                nc = (col + dc) % self.width
                nr = row + dr
                if 0 <= nc < self.width and 0 <= nr < self.height:
                    other = nr * self.width + nc
                    if other in self.floor:
                        moves[name] = other
                        reverse[other] = name
            self.next[index] = moves
            self.edge_move[index] = reverse

    def tile_index(self, x: int, y: int) -> int:
        col = (int(x) >> 3) + self.tile_x_offset
        row = (int(y) >> 3) + self.tile_y_offset
        if 0 <= col < self.width and 0 <= row < self.height:
            return row * self.width + col
        return -1

    def distances(self, dots: set[int]) -> dict[int, int]:
        found = {dot: 0 for dot in dots if dot in self.floor}
        queue = deque(found)
        while queue:
            at = queue.popleft()
            step = found[at] + 1
            for other in self.next.get(at, {}).values():
                if other not in found:
                    found[other] = step
                    queue.append(other)
        return found

    def distances_from(self, start: int) -> dict[int, int]:
        found = self._dist_cache.get(start)
        if found is not None:
            return found
        found = {start: 0}
        queue = deque([start])
        while queue:
            at = queue.popleft()
            step = found[at] + 1
            for other in self.next.get(at, {}).values():
                if other not in found:
                    found[other] = step
                    queue.append(other)
        self._dist_cache[start] = found
        return found

    def path_to(self, start: int, end: int) -> list[int]:
        if start == end:
            return [start]
        parent: dict[int, int] = {start: start}
        queue = deque([start])
        while queue:
            at = queue.popleft()
            for other in self.next.get(at, {}).values():
                if other in parent:
                    continue
                parent[other] = at
                if other == end:
                    path = [end]
                    while path[-1] != start:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return path
                queue.append(other)
        return []


class PacmanTracker:
    """Exact pixel model of Pac-Man movement and dot-eating pauses for one live state."""

    def __init__(
        self,
        pacman: dict[str, Any],
        maze: MazeGraph,
        eaten: set[int] | None = None,
    ) -> None:
        self.maze = maze
        self.width = maze.width
        self.height = maze.height
        self.tiles = maze.tiles
        self.tx = maze.tile_x_offset
        self.ty = maze.tile_y_offset
        self.tunnel = maze.tunnel
        self.wrap = self.width * 8 + (
            int(self.tunnel.get("offscreen_pixels", 0)) if self.tunnel else 0
        )
        self.x = int(pacman["x"])
        self.y = int(pacman["y"])
        self.dir = pacman.get("dir")
        self.desired = pacman.get("desired")
        self.corner_from = pacman.get("corner_from")
        self.normal_pattern = int(pacman["normal_pattern"])
        self.pause_frames = int(pacman.get("pause_frames", 0))
        self.eaten = set() if eaten is None else set(eaten)
        self._floor = maze.floor
        self._dots = maze.dots
        self._energizers = maze.energizers

    def copy(self) -> PacmanTracker:
        other = PacmanTracker.__new__(PacmanTracker)
        other.__dict__.update(self.__dict__)
        other.eaten = set(self.eaten)
        return other

    def tile_index(self, x: int, y: int) -> int:
        col = (x >> 3) + self.tx
        row = (y >> 3) + self.ty
        if 0 <= col < self.width and 0 <= row < self.height:
            return row * self.width + col
        return -1

    def tile_kind(self, col: int, row: int) -> str:
        if 0 <= col < self.width and 0 <= row < self.height:
            return self.tiles[row * self.width + col]
        if self.tunnel and row == self.tunnel["row"]:
            return "floor"
        return "wall"

    def walkable(self, col: int, row: int) -> bool:
        return self.tile_kind(col, row) in ("floor", "dot", "energizer")

    def wrapped_tile(self, col: int, row: int) -> tuple[int, int]:
        if self.tunnel and row == self.tunnel["row"] and (col < 0 or col >= self.width):
            col %= self.width
        return col, row

    def can_move(self, x: int, y: int, direction: str) -> bool:
        col = (x >> 3) + self.tx
        row = (y >> 3) + self.ty
        dc, dr = PIXEL_DIRECTIONS[direction]
        nc = col + dc
        nr = row + dr
        if self.tunnel and nr == self.tunnel["row"] and (nc < 0 or nc >= self.width):
            nc %= self.width
        if 0 <= nc < self.width and 0 <= nr < self.height:
            return nr * self.width + nc in self._floor
        return False

    def in_tunnel_row(self, y: int) -> bool:
        if not self.tunnel:
            return False
        row = (y >> 3) + self.ty
        return row == self.tunnel["row"]

    def move_pixel(self, x: int, y: int, direction: str) -> tuple[int, int]:
        dx, dy = PIXEL_DIRECTIONS[direction]
        nx = x + dx
        ny = y + dy
        if self.tunnel and self.in_tunnel_row(y):
            if nx < 0:
                nx += self.wrap
            elif nx >= self.wrap:
                nx -= self.wrap
        if nx < 0:
            nx = 0
        elif nx >= self.wrap:
            nx = self.wrap - 1
        if ny < 0:
            ny = 0
        elif ny > 255:
            ny = 255
        return nx, ny

    @staticmethod
    def is_center(x: int, y: int) -> bool:
        return (x & 7) == 4 and (y & 7) == 4

    @staticmethod
    def is_center_on_axis(x: int, y: int, direction: str) -> bool:
        if direction in ("Left", "Right"):
            return (x & 7) == 4
        return (y & 7) == 4

    def try_turn_inner(self, desired: str) -> None:
        x, y = self.x, self.y
        current = self.dir
        if current is None:
            if self.can_move(x, y, desired):
                self.dir = desired
            return
        if desired == current or desired == DIRECTION_OPPOSITE[current]:
            if desired == DIRECTION_OPPOSITE[current] and self.can_move(x, y, desired):
                self.dir = desired
            return
        if not self.can_move(x, y, desired):
            return
        offset = ((x & 7) if current in ("Left", "Right") else (y & 7)) - 4
        progress = offset if current in ("Left", "Down") else -offset
        if abs(progress) <= 4:
            self.corner_from = current
            self.dir = desired

    def _move_step(self) -> bool:
        direction = self.dir
        if direction is None:
            return False
        x, y = self.x, self.y
        old = self.corner_from
        if old is not None and self.is_center_on_axis(x, y, old):
            self.corner_from = None
            old = None
        if old is not None:
            if not self.can_move(x, y, direction):
                self.corner_from = None
                return False
            offset = ((x & 7) if old in ("Left", "Right") else (y & 7)) - 4
            progress = offset if old in ("Left", "Down") else -offset
            old_step = old if progress < 0 else (DIRECTION_OPPOSITE[old] if progress > 0 else None)
            nx, ny = self.move_pixel(x, y, direction)
            if old_step is not None:
                nx, ny = self.move_pixel(nx, ny, old_step)
            self.x, self.y = nx, ny
            if self.is_center_on_axis(nx, ny, old):
                self.corner_from = None
        else:
            can_move = self.can_move(x, y, direction) if self.is_center(x, y) else True
            if not can_move:
                return False
            nx, ny = self.move_pixel(x, y, direction)
            self.x, self.y = nx, ny
        col = (self.x >> 3) + self.tx
        row = (self.y >> 3) + self.ty
        if 0 <= col < self.width and 0 <= row < self.height:
            index = row * self.width + col
            if index in self._dots and index not in self.eaten:
                self.eaten.add(index)
                self.pause_frames = 7 if index in self._energizers else 2
        return True

    def frame_step(self, action: int) -> None:
        can_move = self.can_move
        if self.desired is not None:
            current = self.dir
            desired = self.desired
            if current is None:
                if can_move(self.x, self.y, desired):
                    self.dir = desired
            elif current == DIRECTION_OPPOSITE[desired]:
                if can_move(self.x, self.y, desired):
                    self.dir = desired
            elif current != desired:
                self.try_turn_inner(desired)
        for _ in range(2):
            if self.pause_frames > 0:
                self.pause_frames -= 1
            else:
                word = self.normal_pattern
                bit = (word >> 15) & 1
                self.normal_pattern = ((word << 1) & 0xFFFFFFFF) | (word >> 31)
                if bit == 1:
                    if self.desired is not None and self.dir is not None:
                        if self.desired != self.dir and self.corner_from is None:
                            if self.desired == DIRECTION_OPPOSITE[self.dir]:
                                if can_move(self.x, self.y, self.desired):
                                    self.dir = self.desired
                            else:
                                self.try_turn_inner(self.desired)
                    self._move_step()
        self.desired = ACTION_DIRECTION[action]


class RouteData:
    """Recorded route states, tile runs, and feature table for nearest-state matching."""

    def __init__(
        self,
        route_dir: str | Path,
        maze: MazeGraph,
        *,
        max_distance: float | None = None,
    ) -> None:
        folder = Path(route_dir)
        self.maze = maze
        self.keys = [str(key) for key in np.load(folder / "keys.npy", allow_pickle=True).tolist()]
        states = np.load(folder / "states.npy")
        if states.ndim != 2 or states.shape[0] == 0:
            raise ValueError(f"route states must be a nonempty 2-D array: {folder}")
        index = {key: i for i, key in enumerate(self.keys)}
        required = ("pacman_x", "pacman_y")
        missing = [key for key in required if key not in index]
        if missing:
            raise ValueError(f"route is missing fields: {', '.join(missing)}")
        self.max_distance = max_distance
        pacman_x = states[:, index["pacman_x"]]
        pacman_y = states[:, index["pacman_y"]]
        tiles = [
            maze.tile_index(int(px), int(py))
            for px, py in zip(pacman_x.tolist(), pacman_y.tolist(), strict=True)
        ]
        self.tiles = tiles
        run_of: list[int] = []
        run_tiles: list[int] = []
        previous: int | None = None
        for tile in tiles:
            if tile != previous:
                run_tiles.append(tile)
                previous = tile
            run_of.append(len(run_tiles) - 1)
        self.run_of = run_of
        self.run_tiles = run_tiles
        self.by_tile: dict[int, list[int]] = {}
        feat_rows: list[int] = []
        feat_frames: list[int] = []
        substate_index = index.get("level_substate")
        death_index = index.get("death_flag")
        for row in range(states.shape[0]):
            if substate_index is not None and int(states[row, substate_index]) != 3:
                continue
            if death_index is not None and int(states[row, death_index]):
                continue
            if tiles[row] < 0:
                continue
            self.by_tile.setdefault(tiles[row], []).append(len(feat_rows))
            feat_rows.append(row)
            feat_frames.append(row)
        columns = []
        for key, _ in FEATURE_KEYS:
            if key in index:
                columns.append(states[:, index[key]].astype(np.float32))
            else:
                columns.append(np.zeros(states.shape[0], dtype=np.float32))
        all_feat = np.stack(columns, axis=1) if columns else np.zeros((states.shape[0], 0))
        self.feat = (
            all_feat[feat_rows] if feat_rows else np.zeros((0, len(FEATURE_KEYS)), np.float32)
        )
        self.feat_frames = feat_frames
        self.weights = np.array([weight for _, weight in FEATURE_KEYS], dtype=np.float32)
        self.dots_eaten = (
            states[:, index["dots_eaten"]].astype(np.int64) if "dots_eaten" in index else None
        )

    def _vector(self, state: dict[str, Any]) -> np.ndarray:
        return np.array([float(state.get(key, 0)) for key, _ in FEATURE_KEYS], dtype=np.float32)

    def match(self, state: dict[str, Any]) -> int | None:
        frames = self.matches(state, limit=1)
        return frames[0] if frames else None

    def matches(
        self,
        state: dict[str, Any],
        limit: int = 1,
        max_dots_diff: int | None = None,
    ) -> list[int]:
        here = self.maze.tile_index(int(state["pacman_x"]), int(state["pacman_y"]))
        rows = self.by_tile.get(here)
        if not rows:
            return []
        vector = self._vector(state)
        diff = (self.feat[rows] - vector) * self.weights
        dist = (diff * diff).sum(axis=1)
        order = np.argsort(dist)
        found: list[int] = []
        seen_runs: set[int] = set()
        for position in order.tolist():
            if self.max_distance is not None and float(dist[position]) > self.max_distance:
                break
            frame = int(self.feat_frames[rows[position]])
            if (
                max_dots_diff is not None
                and self.dots_eaten is not None
                and abs(int(self.dots_eaten[frame]) - int(state.get("dots_eaten", 0)))
                > max_dots_diff
            ):
                continue
            run = self.run_of[frame]
            if run in seen_runs:
                continue
            seen_runs.add(run)
            found.append(frame)
            if len(found) >= limit:
                break
        return found

    def matches_near(
        self,
        state: dict[str, Any],
        maze: MazeGraph,
        limit: int = 1,
        *,
        max_dots_diff: int = 20,
        max_tile_distance: int = 12,
    ) -> list[int]:
        here = maze.tile_index(int(state["pacman_x"]), int(state["pacman_y"]))
        if here < 0 or not self.feat_frames or self.dots_eaten is None:
            return []
        dist_from_here = maze.distances_from(here)
        frames = np.asarray(self.feat_frames, dtype=np.int64)
        dots = self.dots_eaten[frames]
        live_dots = int(state.get("dots_eaten", 0))
        mask = np.abs(dots - live_dots) <= max_dots_diff
        rows = np.flatnonzero(mask)
        if not len(rows):
            return []
        vector = self._vector(state)
        diff = (self.feat[rows] - vector) * self.weights
        # Pac-Man's exact position is replaced by graph distance to the route tile.
        diff[:, 0] = 0.0
        diff[:, 1] = 0.0
        tile_dist = np.empty(len(rows), dtype=np.float32)
        for index, position in enumerate(rows.tolist()):
            frame = int(frames[position])
            tile = self.tiles[frame]
            distance = dist_from_here.get(tile)
            tile_dist[index] = 1e6 if distance is None else float(distance)
        dist = (diff * diff).sum(axis=1) + (tile_dist * 8.0) ** 2
        order = np.argsort(dist)
        found: list[int] = []
        seen_runs: set[int] = set()
        for position in order.tolist():
            frame = int(frames[rows[position]])
            tile = self.tiles[frame]
            distance = dist_from_here.get(tile)
            if distance is None or distance > max_tile_distance:
                continue
            run = self.run_of[frame]
            if run in seen_runs:
                continue
            seen_runs.add(run)
            found.append(frame)
            if len(found) >= limit:
                break
        return found

    def suffix(self, frame: int) -> list[int]:
        return list(self.run_tiles[self.run_of[frame] :])


class SimRoutePlanner:
    """Route-guided recovery planner for ``SimPacmanEnv``.

    Call ``choose(last_action)`` before each ``env.step`` while playing. The planner tracks
    the live Pac-Man pixel state from the simulator and replans from cloned sim states.
    Defaults use 24 candidate paths, 4 retries, 48-tile paths, 64 rollout steps, 3 route
    suffix candidates, the previous path as a candidate, and a ghost-avoidance penalty of
    1.0 on generated walks. When at most 32 dots remain, random path walks follow the actual
    remaining dots with cached tile distances instead of the static dot-distance map.
    """

    def __init__(
        self,
        env: Any,
        route_dir: str | Path | None = None,
        board: dict[str, Any] | str | Path | None = None,
        *,
        seed: int = 0,
        paths: int = 24,
        retries: int = 4,
        tiles: int = 48,
        steps: int = 64,
        replan: int = 1,
        sticky: float | None = None,
        max_distance: float | None = None,
        route_candidates: int = 3,
        danger_weight: float = 0.0,
        death_penalty: float = 120.0,
        risk_weight: float = 0.0,
        ghost_weight: float = 1.0,
        rollout_sticky: float | None = None,
        common_random: bool = False,
        keep_previous: bool = True,
        route_bonus: float = 0.0,
    ) -> None:
        self.env = env
        if board is None:
            board_data = getattr(env, "board", None)
            if board_data is None:
                board_data = json.loads(env.board_json)
        elif isinstance(board, (str, Path)):
            path = Path(board)
            board_data = json.loads(path.read_text()) if path.exists() else json.loads(str(board))
        else:
            board_data = dict(board)
        self.board = board_data
        self.maze = MazeGraph(self.board)
        self.route = (
            RouteData(route_dir, self.maze, max_distance=max_distance)
            if route_dir is not None
            else None
        )
        self.rng = random.Random(seed)
        self.paths = int(paths)
        self.retries = int(retries)
        self.TILES = int(tiles)
        self.STEPS = int(steps)
        self.replan = max(1, int(replan))
        if sticky is None:
            sticky = float(getattr(env, "sticky_action_prob", 0.25))
        self.sticky = float(sticky)
        self.route_candidates = max(1, int(route_candidates))
        self.danger_weight = float(danger_weight)
        self.death_penalty = float(death_penalty)
        self.risk_weight = min(1.0, max(0.0, float(risk_weight)))
        self.ghost_weight = float(ghost_weight)
        self.rollout_sticky = self.sticky if rollout_sticky is None else float(rollout_sticky)
        self.common_random = bool(common_random)
        self.keep_previous = bool(keep_previous)
        self.route_bonus = float(route_bonus)
        self.path: list[int] | None = None
        self.at = 0
        self.age = 0
        self.scores: dict[str, float] | None = None
        self.plans = 0
        self.route_hits = 0
        self._tracker: PacmanTracker | None = None
        self._sim_ref: Any = None
        self._pending = False
        self._pre_live = False
        self._pre_sim: Any = None
        self._tracker_stale = True

    def forget(self) -> None:
        self.path = None
        self.at = 0
        self.age = 0
        self.scores = None

    def _sim_state(self) -> dict[str, Any]:
        return json.loads(self.env._sim.state_json())

    def _fresh_eaten(self, frame: int) -> set[int]:
        if frame <= 0 or frame > 120:
            return set()
        import killscreen_sim

        sim_class = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)
        if sim_class is None:
            return set()
        fresh = sim_class(self.env.board_json, int(self.env.level))
        state = json.loads(fresh.state_json())
        tracker = PacmanTracker(state["pacman"], self.maze)
        for _ in range(frame):
            tracker.frame_step(0)
        return tracker.eaten

    def _init_tracker(
        self, state: dict[str, Any] | None = None, eaten: set[int] | None = None
    ) -> None:
        if state is None:
            state = self._sim_state()
        if eaten is None:
            eaten = self._fresh_eaten(int(state.get("frame", 0)))
        self._tracker = PacmanTracker(state["pacman"], self.maze, eaten=eaten)
        self._tracker_stale = False

    def _reinit_pacman(self) -> None:
        state = self._sim_state()
        eaten = self._tracker.eaten if self._tracker is not None else None
        self._tracker = PacmanTracker(state["pacman"], self.maze, eaten=eaten)
        self._tracker_stale = False

    def _sync(self) -> dict[str, Any]:
        env = self.env
        if self._sim_ref is not env._sim:
            self._sim_ref = env._sim
            self._pending = False
            self.forget()
            self._init_tracker()
        elif self._pending:
            self._pending = False
            actual = int(getattr(env, "_last_action", 0))
            if self._pre_live and self._tracker is not None:
                for _ in range(4):
                    result = self._pre_sim.step(actual, 1)
                    if "PacmanDied" in result:
                        self._tracker_stale = True
                        break
                    self._tracker.frame_step(actual)
            if not self._is_live(env.last_state):
                self._tracker_stale = True
        state = env.last_state
        if self._is_live(state) and self._tracker_stale:
            self._reinit_pacman()
        return state

    @staticmethod
    def _is_live(state: dict[str, Any]) -> bool:
        return state.get("level_substate") == 3 and not state.get("death_flag")

    def choose(self, last_action: int) -> int:
        """Return the action index to play for the next env step."""
        env = self.env
        state = self._sync()
        if not self._is_live(state):
            self.forget()
            self._pre_live = False
            self._pending = True
            self._pre_sim = env._sim.clone()
            return 0
        tracker = self._tracker
        assert tracker is not None
        here = self.maze.tile_index(tracker.x, tracker.y)
        move: str | None = None
        self.scores = None
        if self.path is not None and self.age < self.replan:
            self.at, move = self._follow(here)
        if move is None and here in self.maze.next and (self.maze.dots - tracker.eaten):
            self.path = self._plan(here, tracker, int(last_action), state)
            self.at, move = self._follow(here)
            self.age = 0
        self.age += 1
        action = int(last_action) if move is None else ACTION_INDEX[move]
        self._pre_live = True
        self._pre_sim = env._sim.clone()
        self._pending = True
        return action

    def _move_between(self, start: int, end: int) -> str | None:
        return self.maze.edge_move.get(start, {}).get(end)

    def _follow(self, here: int) -> tuple[int, str | None]:
        path = self.path
        if path is None:
            return self.at, None
        for index in range(self.at, min(self.at + 4, len(path))):
            if path[index] == here:
                if index + 1 < len(path):
                    return index, self._move_between(here, path[index + 1])
                return index, None
        if self.at < len(path):
            move = self._move_between(here, path[self.at])
            if move is not None:
                return self.at, move
        return self.at, None

    def _follow_path(self, path: list[int], here: int, index: int) -> tuple[int, str | None]:
        for candidate in range(index, min(index + 4, len(path))):
            if path[candidate] == here:
                if candidate + 1 < len(path):
                    return candidate, self._move_between(here, path[candidate + 1])
                return candidate, None
        if index < len(path):
            return index, self._move_between(here, path[index])
        return index, None

    def _ghost_penalty(self, tile: int, threat: dict[int, int] | None) -> float:
        if threat is None or self.ghost_weight <= 0.0:
            return 0.0
        gap = threat.get(tile, 8)
        return self.ghost_weight * max(0, 8 - min(gap, 8))

    def _walk(
        self,
        at: int,
        heading: str,
        distance: dict[int, int],
        greed: float,
        first: str | None = None,
        remaining: set[int] | None = None,
        threat: dict[int, int] | None = None,
    ) -> list[int]:
        path = [at]
        seen = {at}
        left = set(remaining) if remaining is not None and len(remaining) <= 32 else None
        if left is not None:
            left.discard(at)
        back = BACK.get(heading) if self.rng.random() < 0.75 else None
        if first is not None and first in self.maze.next.get(at, {}):
            at = self.maze.next[at][first]
            back = BACK[first]
            path.append(at)
            seen.add(at)
            if left is not None:
                left.discard(at)
        while len(path) < self.TILES:
            ways = self.maze.next.get(at, {})
            if not ways:
                break
            options = [move for move in ways if move != back] or list(ways)
            if self.rng.random() < greed:
                if left:
                    move = min(
                        options,
                        key=lambda m: (
                            20 * (ways[m] in seen)
                            + (
                                0
                                if ways[m] in left
                                else min(
                                    self.maze.distances_from(ways[m]).get(dot, 99) for dot in left
                                )
                            )
                            + self._ghost_penalty(ways[m], threat),
                            self.rng.random(),
                        ),
                    )
                else:
                    move = min(
                        options,
                        key=lambda m: (
                            20 * (ways[m] in seen)
                            + distance.get(ways[m], 99)
                            + self._ghost_penalty(ways[m], threat)
                            + self.rng.random()
                        ),
                    )
            else:
                move = self.rng.choice(options)
            at = ways[move]
            back = BACK[move]
            path.append(at)
            seen.add(at)
            if left is not None:
                left.discard(at)
                if not left:
                    break
        return path

    def _plan(
        self,
        here: int,
        tracker: PacmanTracker,
        last_action: int,
        live_state: dict[str, Any],
    ) -> list[int]:
        self.plans += 1
        remaining = self.maze.dots - tracker.eaten
        distance = self.maze.distances(remaining)
        threat: dict[int, int] | None = None
        if self.ghost_weight > 0.0:
            ghost_tiles: set[int] = set()
            for name in ("blinky", "pinky", "inky", "clyde"):
                if live_state.get(f"{name}_state", 0) != 0:
                    continue
                gx = live_state.get(f"{name}_x")
                gy = live_state.get(f"{name}_y")
                if gx is None or gy is None:
                    continue
                tile = self.maze.tile_index(int(gx), int(gy))
                if tile >= 0:
                    ghost_tiles.add(tile)
            if ghost_tiles:
                threat = self.maze.distances(ghost_tiles)
        tries: list[tuple[list[int], list[float]]] = []
        route_keys: set[tuple[int, ...]] = set()
        seen_paths: set[tuple[int, ...]] = set()
        if self.keep_previous and self.path is not None and here in self.path[:-1]:
            previous = list(self.path[self.path.index(here) : self.TILES])
            if len(previous) < self.TILES and len(previous) >= 2:
                heading = self._move_between(previous[-2], previous[-1])
                if heading is not None:
                    previous += self._walk(
                        previous[-1],
                        heading,
                        distance,
                        0.8,
                        remaining=remaining,
                        threat=threat,
                    )[1:]
            key = tuple(previous[: self.TILES])
            if len(key) >= 2 and key not in seen_paths:
                seen_paths.add(key)
                tries.append((list(key), []))
        if self.route is not None:
            for frame in self.route.matches(live_state, self.route_candidates):
                suffix = self.route.suffix(frame)
                if len(suffix) < 2 or suffix[0] != here:
                    continue
                kept = list(suffix[: self.TILES])
                if len(kept) < self.TILES and len(kept) >= 2:
                    heading = self._move_between(kept[-2], kept[-1])
                    if heading is not None:
                        kept += self._walk(
                            kept[-1],
                            heading,
                            distance,
                            0.8,
                            remaining=remaining,
                            threat=threat,
                        )[1:]
                key = tuple(kept[: self.TILES])
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                route_keys.add(key)
                self.route_hits += 1
                tries.append((list(key), []))
        ways = list(self.maze.next.get(here, {}).keys())
        if not ways:
            return [here]
        while len(tries) < self.paths:
            greed = self.rng.choice((0.9, 0.6, 0.2))
            turn = len(tries)
            first = ways[turn // 2 % len(ways)] if turn % 2 else None
            heading = ACTIONS[last_action] if 0 <= last_action < len(ACTIONS) else "noop"
            tries.append(
                (
                    self._walk(
                        here,
                        heading,
                        distance,
                        greed,
                        first,
                        remaining=remaining,
                        threat=threat,
                    ),
                    [],
                )
            )
        masks: list[list[float]] | None = None
        if self.common_random:
            base = self.rng.getrandbits(64)
            masks = []
            for trial in range(self.retries + 1):
                rng = random.Random(base + trial * 0x9E3779B97F4A7C15)
                masks.append([rng.random() for _ in range(self.STEPS)])
        for path, values in tries:
            bonus = self.route_bonus if tuple(path[: self.TILES]) in route_keys else 0.0
            values.append(
                self._play(
                    path,
                    last_action,
                    tracker,
                    distance,
                    remaining,
                    None if masks is None else masks[0],
                )
                + bonus
            )
        tries.sort(key=lambda item: item[1][0], reverse=True)
        starts: dict[str, list[tuple[list[int], list[float]]]] = {move: [] for move in ways}
        for path, values in tries:
            if len(path) > 1:
                move = self._move_between(here, path[1])
                if move in starts:
                    starts[move].append((path, values))
        best = [item for found in starts.values() for item in found[:2]]
        if tries and all(item is not tries[0] for item in best):
            best.append(tries[0])
        for path, values in best:
            bonus = self.route_bonus if tuple(path[: self.TILES]) in route_keys else 0.0
            for trial in range(self.retries):
                mask = None if masks is None else masks[trial + 1]
                values.append(
                    self._play(path, last_action, tracker, distance, remaining, mask) + bonus
                )
        worth = [(self._aggregate(values), path) for path, values in best]
        self.scores = {}
        for move in ways:
            scores = [
                value
                for value, path in worth
                if len(path) > 1 and self._move_between(here, path[1]) == move
            ]
            if scores:
                self.scores[move] = max(scores)
        return max(worth, key=lambda item: item[0])[1]

    def _aggregate(self, values: list[float]) -> float:
        mean = sum(values) / len(values)
        if self.risk_weight <= 0.0:
            return mean
        return (1.0 - self.risk_weight) * mean + self.risk_weight * min(values)

    def _play(
        self,
        path: list[int],
        last_action: int,
        tracker: PacmanTracker,
        distance: dict[int, int],
        remaining: set[int],
        sticky_mask: list[float] | None = None,
    ) -> float:
        sim = self.env._sim.clone()
        tr = tracker.copy()
        here = self.maze.tile_index(tr.x, tr.y)
        index = 0
        held = last_action
        previous = last_action
        value = 0.0
        sticky = self.rollout_sticky
        rng = self.rng
        for step in range(self.STEPS):
            index, move = self._follow_path(path, here, index)
            if move is not None:
                held = ACTION_INDEX[move]
            draw = rng.random() if sticky_mask is None else sticky_mask[step]
            if draw >= sticky:
                last = held
            else:
                last = previous
            previous = last
            result = sim.step(last, 4)
            for _ in range(4):
                tr.frame_step(last)
            if "PacmanDied" in result:
                return value - self.death_penalty + step
            if "LevelCleared" in result:
                return value + 40.0
            gained = result.count("DotEaten") + result.count("EnergizerEaten")
            value += gained * (1.0 - step / 200.0)
            here = self.maze.tile_index(tr.x, tr.y)
            if index >= len(path) - 1:
                break
        left_now = remaining - tr.eaten
        if 0 < len(left_now) <= 32 and here >= 0:
            here_distances = self.maze.distances_from(here)
            away = min(here_distances.get(dot, 99) for dot in left_now)
        else:
            away = distance.get(here, 20)
        value -= 0.25 * min(away, 40)
        if self.danger_weight > 0:
            coords = _COORD_PATTERN.findall(sim.state_json())
            if len(coords) >= 5:
                pac = self.maze.tile_index(int(coords[0][0]), int(coords[0][1]))
                near = 4
                if pac >= 0:
                    pcol, prow = divmod(pac, self.maze.width)
                    for gx, gy in coords[1:5]:
                        ghost = self.maze.tile_index(int(gx), int(gy))
                        if ghost < 0:
                            continue
                        gcol, grow = divmod(ghost, self.maze.width)
                        gap = abs(pcol - gcol) + abs(prow - grow)
                        if gap < near:
                            near = gap
                value -= self.danger_weight * max(0, 4 - near)
        return value


def evaluate_seed(
    seed: int,
    *,
    board: str | Path,
    route_dir: str | Path | None,
    level: int = 21,
    sticky: float = 0.25,
    start_delay_max_frames: int = 30,
    frame_skip: int = 4,
    obs_mode: str = "maze_turns",
    max_steps: int = 5000,
    paths: int = 24,
    retries: int = 4,
    tiles: int = 48,
    steps: int = 64,
    replan: int = 1,
    route_candidates: int = 3,
    danger_weight: float = 0.0,
    death_penalty: float = 120.0,
    risk_weight: float = 0.0,
    ghost_weight: float = 1.0,
    rollout_sticky: float | None = None,
    common_random: bool = False,
    keep_previous: bool = True,
    route_bonus: float = 0.0,
    planner_seed: int | None = None,
) -> dict[str, Any]:
    """Play one level-21 game with ``SimPacmanEnv`` and the route planner."""
    from killscreen.sim_env import SimPacmanEnv

    env = SimPacmanEnv(
        board,
        level=level,
        sticky_action_prob=sticky,
        start_delay_max_frames=start_delay_max_frames,
        frame_skip=frame_skip,
        obs_mode=obs_mode,
    )
    obs, info = env.reset(seed=seed)
    del obs
    raw_level = int(info["level"])
    planner = SimRoutePlanner(
        env,
        route_dir,
        board,
        seed=seed if planner_seed is None else planner_seed,
        paths=paths,
        retries=retries,
        tiles=tiles,
        steps=steps,
        replan=replan,
        sticky=sticky,
        route_candidates=route_candidates,
        danger_weight=danger_weight,
        death_penalty=death_penalty,
        risk_weight=risk_weight,
        ghost_weight=ghost_weight,
        rollout_sticky=rollout_sticky,
        common_random=common_random,
        keep_previous=keep_previous,
        route_bonus=route_bonus,
    )
    began = time.perf_counter()
    cleared = False
    steps_played = 0
    terminated = truncated = False
    while steps_played < max_steps:
        action = planner.choose(int(env._last_action))
        obs, _reward, terminated, truncated, info = env.step(action)
        del obs
        steps_played += 1
        if int(info["level"]) > raw_level:
            cleared = True
            break
        if terminated or truncated:
            break
    seconds = time.perf_counter() - began
    lives_left = int(info.get("lives", 0))
    lives_lost = 3 - lives_left
    result = {
        "seed": int(seed),
        "cleared": bool(cleared),
        "lives_left": lives_left,
        "lives_lost": lives_lost,
        "steps": steps_played,
        "dots_eaten": int(info.get("dots_eaten") or 0),
        "score": int(info.get("score") or 0),
        "plans": planner.plans,
        "route_hits": planner.route_hits,
        "seconds": round(seconds, 3),
        "seconds_per_step": round(seconds / max(1, steps_played), 5),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
    env.close()
    return result


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    return evaluate_seed(**task)


def run_evaluation(
    seeds: list[int],
    *,
    workers: int = 1,
    progress: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    tasks = [{"seed": seed, **kwargs} for seed in seeds]
    began = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            row = _worker(task)
            results.append(row)
            if progress:
                print(json.dumps(row), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for row in pool.map(_worker, tasks):
                results.append(row)
                if progress:
                    print(json.dumps(row), flush=True)
    seconds = time.perf_counter() - began
    count = len(results)
    total_steps = sum(row["steps"] for row in results)
    summary = {
        "games": count,
        "boards_cleared": sum(1 for row in results if row["cleared"]),
        "clear_rate": round(sum(1 for row in results if row["cleared"]) / max(1, count), 4),
        "mean_lives_lost": round(sum(row["lives_lost"] for row in results) / max(1, count), 3),
        "mean_steps": round(total_steps / max(1, count), 2),
        "mean_game_seconds": round(sum(row["seconds"] for row in results) / max(1, count), 3),
        "mean_seconds_per_step": round(
            sum(row["seconds_per_step"] for row in results) / max(1, count), 5
        ),
        "wall_seconds": round(seconds, 2),
        "workers": workers,
        "results": results,
    }
    return summary


def _parse_seeds(text: str) -> list[int]:
    if "-" in text:
        first, last = text.split("-", 1)
        return list(range(int(first), int(last) + 1))
    return [int(part) for part in text.split(",") if part]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, help="path to runtime board JSON")
    parser.add_argument("--route-dir", default=None, help="directory with keys.npy and states.npy")
    parser.add_argument("--seeds", default="720000-720099", help="first-last or comma list")
    parser.add_argument("--level", type=int, default=21)
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--obs-mode", default="maze_turns")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--paths", type=int, default=24)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--tiles", type=int, default=48)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--replan", type=int, default=1)
    parser.add_argument("--route-candidates", type=int, default=3)
    parser.add_argument("--danger-weight", type=float, default=0.0)
    parser.add_argument("--death-penalty", type=float, default=120.0)
    parser.add_argument("--risk-weight", type=float, default=0.0)
    parser.add_argument("--ghost-weight", type=float, default=1.0)
    parser.add_argument("--rollout-sticky", type=float, default=None)
    parser.add_argument("--common-random", action="store_true")
    parser.add_argument("--keep-previous", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--route-bonus", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)
    summary = run_evaluation(
        _parse_seeds(args.seeds),
        workers=args.workers,
        board=args.board,
        route_dir=args.route_dir,
        level=args.level,
        sticky=args.sticky,
        start_delay_max_frames=args.start_delay_max_frames,
        obs_mode=args.obs_mode,
        max_steps=args.max_steps,
        paths=args.paths,
        retries=args.retries,
        tiles=args.tiles,
        steps=args.steps,
        replan=args.replan,
        route_candidates=args.route_candidates,
        danger_weight=args.danger_weight,
        death_penalty=args.death_penalty,
        risk_weight=args.risk_weight,
        ghost_weight=args.ghost_weight,
        rollout_sticky=args.rollout_sticky,
        common_random=args.common_random,
        keep_previous=args.keep_previous,
        route_bonus=args.route_bonus,
    )
    public = {key: value for key, value in summary.items() if key != "results"}
    print(json.dumps(public, sort_keys=True), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
