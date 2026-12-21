"""What Pac-Man can reach, and how soon each ghost can: the "maze" observation.

Everything comes from RAM and the tilemap. Distances are in tiles along the
corridors. A ghost's are for the way it is heading, since it cannot turn back by
choice; the few tiles where ghosts may not turn up are ignored.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from killscreen.game import GameDef
from killscreen.maze import Maze
from killscreen.text import tile_position

WAYS = ("up", "down", "left", "right")
FAR = 60
# Nobody moves this many pixels in a step, except through the tunnel or to a start position.
JUMP = 16


def feature_count(game: GameDef) -> int:
    ghosts = len(game.ghosts)
    return len(WAYS) * (8 + 2 * ghosts) + 8 * ghosts + 12


def heading(dx: int, dy: int, before: int) -> int:
    """1-4 for up, down, left, right; `before` when standing still or moved elsewhere."""
    if (dx, dy) == (0, 0) or max(abs(dx), abs(dy)) > JUMP:
        return before
    if abs(dx) > abs(dy):
        # pacman_x and the ghosts' x grow to the left.
        return 3 if dx > 0 else 4
    return 2 if dy > 0 else 1


class MazeView:
    """Call `forget` when a game starts, then `observe` once per step."""

    def __init__(self, game: GameDef, vram: bytes) -> None:
        spec = game.text
        assert spec is not None
        self.game = game
        maze = Maze(game, vram)
        self.tiles = sorted(maze.next)
        self.number = {at: i for i, at in enumerate(self.tiles)}
        self.where = np.array(self.tiles)
        self.next = np.full((len(self.tiles), 5), -1)
        for at, ahead in maze.next.items():
            for way, to in ahead.items():
                self.next[self.number[at], 1 + WAYS.index(way)] = self.number[to]
        self.junction = (self.next >= 0).sum(axis=1) >= 3
        self.cells = np.array(
            [c * spec.grid_stride + r + spec.grid_row_offset for c, r in self.tiles]
        )
        self.steps = np.array([self._reach(i, 0, turns_back=True) for i in range(len(self.tiles))])
        self.chase = np.array(
            [
                [self._reach(i, way, turns_back=False) for way in range(5)]
                for i in range(len(self.tiles))
            ]
        )
        self.forget()

    def _reach(self, start: int, way: int, *, turns_back: bool) -> np.ndarray:
        """Tiles from `start` to every tile, facing `way` (0: free to go any way)."""
        back = {1: 2, 2: 1, 3: 4, 4: 3}
        found = np.full(len(self.tiles), FAR, dtype=np.int16)
        found[start] = 0
        queue, seen = deque([(start, way, 0)]), set()
        while queue:
            at, facing, count = queue.popleft()
            for turn in range(1, 5):
                to = self.next[at, turn]
                key = to if turns_back else (to, turn)
                if to < 0 or key in seen or (not turns_back and turn == back.get(facing)):
                    continue
                seen.add(key)
                found[to] = min(found[to], count + 1)
                queue.append((to, turn, count + 1))
        return found

    def forget(self) -> None:
        self.before: dict[str, int] | None = None
        self.facing = {name: 0 for name in ("pacman", *(g.name for g in self.game.ghosts))}

    def _tile(self, at: tuple[int, int]) -> int:
        """The tile at `at`, or the nearest one for the ghost house and the tunnel's ends."""
        if at in self.number:
            return self.number[at]
        return int(np.abs(self.where - at).sum(axis=1).argmin())

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        spec = self.game.text
        assert spec is not None
        if self.before is not None and any(state[k] != self.before[k] for k in ("level", "lives")):
            # Everyone goes back to a start position, facing a way not seen yet.
            self.forget()
        if self.before is not None:
            for name, way in self.facing.items():
                dx, dy = (state[f"{name}_{axis}"] - self.before[f"{name}_{axis}"] for axis in "xy")
                self.facing[name] = heading(dx, dy, way)
        self.before = state
        tiles = np.frombuffer(vram, dtype=np.uint8)[self.cells]
        energizers = np.flatnonzero(tiles == spec.energizer_tile)
        dots = np.flatnonzero((tiles == spec.dot_tile) | (tiles == spec.energizer_tile))
        pacman = tile_position(self.game, state["pacman_x"], state["pacman_y"])
        here = self._tile(pacman)

        hunters = np.full(len(self.tiles), FAR, dtype=np.int16)
        ghosts = []
        for ghost in self.game.ghosts:
            name = ghost.name
            at = tile_position(self.game, state[f"{name}_x"], state[f"{name}_y"])
            # In the house, or parked above the maze while Pac-Man dies; the tunnel is neither.
            away = at not in self.number and (0 <= at[0] < spec.grid_width or at[1] < 0)
            out = state[f"{name}_state"] == 0 and not away
            scared = bool(state[f"{name}_frightened"])
            reach = self.chase[self._tile(at), self.facing[name]]
            if out and not scared:
                hunters = np.minimum(hunters, reach)
            ghosts.append((name, at, out, scared, reach))

        values: list[float] = []
        for way in range(1, 5):
            to = self.next[here, way]
            if to < 0:
                values += [0.0] * (8 + 2 * len(ghosts))
                continue
            mine = self.steps[to] + 1
            safe = mine + 1 < hunters
            room = self._room(here, to, safe)
            count = len(room) - 2 + int(safe[to])
            inside = np.zeros(len(self.tiles), dtype=bool)
            inside[room] = True
            values += [
                1.0,
                float(safe[to]),
                min(count, 60) / 60,
                min(int(self.junction[room[1:]].sum()) if safe[to] else 0, 12) / 12,
                min(int(mine[dots].min()) if len(dots) else 40, 40) / 40,
                min(int(mine[energizers].min()) if len(energizers) else 40, 40) / 40,
                min(int(hunters[to]), 30) / 30,
                int(inside[dots].sum()) / 30,
            ]
            for _, _, out, scared, reach in ghosts:
                far = min(int(reach[to]), 30) / 30
                values += [far, (1 - far) if scared and out else 0.0]
        for name, at, out, scared, _ in ghosts:
            values += [
                float(out),
                float(scared),
                (at[0] - pacman[0]) / 28,
                (at[1] - pacman[1]) / 31,
            ]
            values += [float(self.facing[name] == way) for way in range(1, 5)]
        values += [
            min(state["energizer_timer"], 720) / 720,
            len(dots) / 244,
            min(state["level"], 20) / 20,
            pacman[0] / 28,
            pacman[1] / 31,
            (state["pacman_x"] & 7) / 8,
            (state["pacman_y"] & 7) / 8,
        ]
        values += [float(self.facing["pacman"] == way) for way in range(5)]
        return np.array(values, dtype=np.float32)

    def _room(self, here: int, to: int, safe: np.ndarray) -> list[int]:
        """`here`, `to`, and every tile past `to` that Pac-Man reaches before a ghost."""
        room, seen = [here, to], {here, to}
        queue = deque([to] if safe[to] else [])
        while queue:
            for ahead in self.next[queue.popleft(), 1:]:
                if ahead >= 0 and ahead not in seen and safe[ahead]:
                    seen.add(ahead)
                    room.append(int(ahead))
                    queue.append(ahead)
        return room


def _record_count(game: GameDef, prefix: str) -> int:
    indices = set()
    head = prefix + "_"
    for key in game.ram:
        if not key.startswith(head):
            continue
        index = key[len(head) :].split("_", 1)[0]
        if index.isdigit():
            indices.add(int(index))
    return max(indices) + 1 if indices else 0


def dkong_feature_count(game: GameDef) -> int:
    return 16 + 4 * (
        _record_count(game, "barrel")
        + _record_count(game, "fireball")
        + _record_count(game, "ladder_pos")
    )


class DkongView:
    """Compact Donkey Kong observation from RAM: Mario, barrels, fireballs, ladders."""

    def __init__(self, game: GameDef) -> None:
        self.barrels = _record_count(game, "barrel")
        self.fireballs = _record_count(game, "fireball")
        self.ladders = _record_count(game, "ladder_pos")

    def observe(self, state: dict[str, int]) -> np.ndarray:
        mx = float(state["mario_x"])
        my = float(state["mario_y"])
        bonus_start = max(1, state["bonus_start"])
        values = [
            mx / 256.0,
            my / 256.0,
            float(state["mario_on_ladder"]),
            float(state["mario_jumping"]),
            min(state.get("mario_jump_frames", 0), 64) / 64.0,
            float(state["mario_past_apex"]),
            float(state["mario_hammer"]),
            float(state["mario_alive"]),
            min(state["lives"], 6) / 6.0,
            min(state["level"], 10) / 10.0,
            min(state["screen"], 4) / 4.0,
            min(max(state["bonus_left"], 0), bonus_start) / bonus_start,
            min(state["difficulty"], 5) / 5.0,
            float(state.get("oil_lit", 0)),
            min(max(state["score"], 0), 100000) / 100000.0,
            min(state["mode"], 3) / 3.0,
        ]
        for prefix, count in (
            ("barrel", self.barrels),
            ("fireball", self.fireballs),
        ):
            for i in range(count):
                status = state[f"{prefix}_{i}_status"]
                if status:
                    x = float(state[f"{prefix}_{i}_x"])
                    y = float(state[f"{prefix}_{i}_y"])
                    values += [1.0, min(status, 2) / 2.0, (x - mx) / 256.0, (y - my) / 256.0]
                else:
                    values += [0.0, 0.0, 0.0, 0.0]
        for i in range(self.ladders):
            x = state[f"ladder_pos_{i}_x"]
            if x:
                y0 = float(state[f"ladder_y0_{i}_y"])
                y1 = float(state[f"ladder_y1_{i}_y"])
                values += [1.0, (x - mx) / 256.0, (y0 - my) / 256.0, (y1 - my) / 256.0]
            else:
                values += [0.0, 0.0, 0.0, 0.0]
        return np.array(values, dtype=np.float32)
