"""The maze and distances along it, read from the video RAM tilemap."""

from __future__ import annotations

from collections import deque

from killscreen.game import GameDef
from killscreen.text import tile_position

Tile = tuple[int, int]

# The tilemap's columns run right to left, so "left" is one column up.
MOVES = {"up": (0, -1), "down": (0, 1), "left": (1, 0), "right": (-1, 0)}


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


def dot_distance(game: GameDef, state: dict[str, int], vram: bytes) -> int | None:
    """Tiles Pac-Man must travel to the nearest dot or energizer.

    None when no dot can be reached, or while Pac-Man is off the grid (the ends
    of the tunnel).
    """
    spec = game.text
    assert spec is not None
    dots = (spec.dot_tile, spec.energizer_tile)
    start = tile_position(game, state["pacman_x"], state["pacman_y"])

    def tile(col: int, row: int) -> int | None:
        if not (0 <= col < spec.grid_width and 0 <= row < spec.grid_height):
            return None
        return vram[col * spec.grid_stride + row + spec.grid_row_offset]

    if tile(*start) not in (*dots, spec.empty_tile):
        return None
    seen, ring, distance = {start}, [start], 0
    while ring:
        if any(tile(*at) in dots for at in ring):
            return distance
        ahead = []
        for col, row in ring:
            # The tunnel joins the left and right edges.
            for at in (
                ((col + 1) % spec.grid_width, row),
                ((col - 1) % spec.grid_width, row),
                (col, row + 1),
                (col, row - 1),
            ):
                if at not in seen and tile(*at) in (*dots, spec.empty_tile):
                    seen.add(at)
                    ahead.append(at)
        ring, distance = ahead, distance + 1
    return None
