"""Pick Pac-Man's next move by playing paths ahead in MAME.

The planner saves the live machine, tries paths through the maze from that state,
and loads it back, so it predicts the ghosts with the game's own code. Each try
draws its own sticky actions: the planner never learns which moves will stick in
the game being played.
"""

from __future__ import annotations

import random
from collections import deque

from killscreen.env import KillscreenEnv
from killscreen.game import GameDef
from killscreen.text import tile_position

Tile = tuple[int, int]

# The tilemap's columns run right to left, so "left" is one column up.
MOVES = {"up": (0, -1), "down": (0, 1), "left": (1, 0), "right": (-1, 0)}
BACK = {"up": "down", "down": "up", "left": "right", "right": "left"}
ROOT = "planner"
TILES = 26
STEPS = 64
REPLAN_EVERY = 5


class Maze:
    """Tiles Pac-Man can stand on, how they join up, and where the dots are."""

    def __init__(self, game: GameDef, vram: bytes) -> None:
        spec = game.text
        assert spec is not None
        food = (spec.dot_tile, spec.energizer_tile)
        tiles = {
            (col, row): vram[col * spec.grid_stride + row + spec.grid_row_offset]
            for col in range(spec.grid_width)
            for row in range(spec.grid_height)
        }
        self.dots = {at for at, tile in tiles.items() if tile in food}
        floor = {at for at, tile in tiles.items() if tile in (*food, spec.empty_tile)}
        self.next: dict[Tile, dict[str, Tile]] = {}
        for col, row in floor:
            ahead = {m: ((col + dc) % spec.grid_width, row + dr) for m, (dc, dr) in MOVES.items()}
            self.next[col, row] = {m: at for m, at in ahead.items() if at in floor}

    def distances(self, dots: set[Tile]) -> dict[Tile, int]:
        """Tiles from each tile to the nearest of `dots`."""
        found = dict.fromkeys(dots, 0)
        queue = deque(found)
        while queue:
            at = queue.popleft()
            for to in self.next[at].values():
                if to not in found:
                    found[to] = found[at] + 1
                    queue.append(to)
        return found

    def move(self, here: Tile, there: Tile) -> str | None:
        return next((m for m, at in self.next.get(here, {}).items() if at == there), None)


def follow(maze: Maze, path: list[Tile], at: Tile, index: int) -> tuple[int, str | None]:
    """Index of `at` on the path and the move to hold; None when off the path or at its end."""
    for i in range(index, min(index + 4, len(path))):
        if path[i] == at:
            return i, maze.move(at, path[i + 1]) if i + 1 < len(path) else None
    return index, maze.move(at, path[index])


class Planner:
    """Plans for one env. Call `choose` before each step, while play is live."""

    def __init__(
        self,
        env: KillscreenEnv,
        *,
        seed: int,
        paths: int = 24,
        retries: int = 4,
    ) -> None:
        self.env, self.game = env, env.game
        self.rng = random.Random(seed)
        self.paths, self.retries = paths, retries
        self.index = {a.name: i for i, a in enumerate(self.game.actions)}
        self.forget()

    def forget(self) -> None:
        """Drop the plan, when a life or a level ends."""
        self.path: list[Tile] | None = None
        self.at, self.age, self.held = 0, 0, "noop"
        # What each open move was worth, for the choice just made; None between plans.
        self.scores: dict[str, float] | None = None

    def choose(self, last_action: int) -> int:
        """Action to hold next; `last_action` is the one the env last ran."""
        state = self.env.last_state
        here = tile_position(self.game, state["pacman_x"], state["pacman_y"])
        move, self.scores = None, None
        if self.path is not None and self.age < REPLAN_EVERY:
            self.at, move = follow(self.maze, self.path, here, self.at)
        if move is None:
            vram = self.env.last_vram
            assert vram is not None
            self.maze = Maze(self.game, vram)
            if here in self.maze.next and self.maze.dots:
                self.path = self._plan(state, here, self.game.actions[last_action].name)
                self.at, self.age = 0, 0
                move = self.maze.move(here, self.path[1])
        self.age += 1
        # Between the ends of the tunnel there is no tile to plan from: keep going.
        self.held = move or self.held
        return self.index[self.held]

    def _plan(self, state: dict[str, int], here: Tile, last: str) -> list[Tile]:
        distance = self.maze.distances(self.maze.dots)
        tries: list[tuple[list[Tile], list[float]]] = []
        ways = list(self.maze.next[here])
        if self.path is not None and here in self.path[:-1]:
            kept = self.path[self.path.index(here) :]
            heading = self.maze.move(kept[-2], kept[-1])
            assert heading is not None
            kept += self._walk(kept[-1], heading, distance, 0.8)[1:]
            tries.append((kept[:TILES], []))
        while len(tries) < self.paths:
            greed = self.rng.choice((0.9, 0.6, 0.2))
            # Every other path starts with a set move, so that each one gets a score.
            turn = len(tries)
            first = ways[turn // 2 % len(ways)] if turn % 2 else None
            tries.append((self._walk(here, last, distance, greed, first), []))
        self.env._bridge.save_state(ROOT)
        kept_try = tries[0]
        for path, values in tries:
            values.append(self._play(path, last, state))
        tries.sort(key=lambda t: t[1][0], reverse=True)
        starts = {m: [t for t in tries if t[0][1] == self.maze.next[here][m]] for m in ways}
        best = [t for found in starts.values() for t in found[:2]]
        if not any(t is kept_try for t in best):
            best.append(kept_try)
        for path, values in best:
            values += [self._play(path, last, state) for _ in range(self.retries)]
        self._rewind(last)
        worth = [(sum(values) / len(values), path) for path, values in best]
        self.scores = {
            m: max(v for v, path in worth if path[1] == self.maze.next[here][m])
            for m, found in starts.items()
            if found
        }
        return max(worth, key=lambda w: w[0])[1]

    def _walk(
        self,
        at: Tile,
        heading: str,
        distance: dict[Tile, int],
        greed: float,
        first: str | None = None,
    ) -> list[Tile]:
        """A random path that takes the shortest way to a dot at `greed` of its junctions."""
        path, seen = [at], {at}
        back = BACK.get(heading) if self.rng.random() < 0.75 else None
        if first is not None:
            at, back = self.maze.next[at][first], BACK[first]
            path.append(at)
            seen.add(at)
        while len(path) < TILES:
            ways = self.maze.next[at]
            options = [m for m in ways if m != back] or list(ways)
            if self.rng.random() < greed:
                move = min(
                    options,
                    key=lambda m: (
                        20 * (ways[m] in seen) + distance.get(ways[m], 99) + self.rng.random()
                    ),
                )
            else:
                move = self.rng.choice(options)
            at, back = ways[move], BACK[move]
            path.append(at)
            seen.add(at)
        return path

    def _rewind(self, last: str) -> None:
        """Back to the saved state. A load runs one frame with the input left held:
        hold the live game's last action, not the end of some other try."""
        bridge = self.env._bridge
        bridge.step(self.game.action_input_string(last), 1, pixels=False)
        bridge.load_state(ROOT)

    def _play(self, path: list[Tile], last: str, before: dict[str, int]) -> float:
        """Play a path from the saved state and score it: dots soon, and alive at the end."""
        env, game = self.env, self.game
        self._rewind(last)
        here, index, held = path[0], 0, last
        eaten, value = before["dots_eaten"], 0.0
        for step in range(STEPS):
            index, move = follow(self.maze, path, here, index)
            held = move or held
            if self.rng.random() >= env.sticky_action_prob:
                last = held
            values, _, _ = env._bridge.step(
                game.action_input_string(last), env.frame_skip, reads=env._reads, pixels=False
            )
            state = game.decode_state(values)
            if state["death_flag"] or state["lives"] < before["lives"]:
                return value - 120 + step
            if state["level"] != before["level"] or state["dots_remaining"] == 0:
                return value + 40
            value += (state["dots_eaten"] - eaten) * (1 - step / 200)
            eaten = state["dots_eaten"]
            here = tile_position(game, state["pacman_x"], state["pacman_y"])
            if index == len(path) - 1:
                break
        left = self.maze.dots - set(path[: index + 1])
        away = self.maze.distances(left).get(here, 20) if left else 0
        hunters = [
            tile_position(game, state[f"{g.name}_x"], state[f"{g.name}_y"])
            for g in game.ghosts
            if state[f"{g.name}_state"] == 0 and not state[f"{g.name}_frightened"]
        ]
        near = min((abs(here[0] - c) + abs(here[1] - r) for c, r in hunters), default=4)
        return value - 0.25 * min(away, 40) - 2 * max(0, 4 - near)
