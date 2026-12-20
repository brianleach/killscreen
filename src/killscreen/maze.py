"""Distances along the maze, read from the video RAM tilemap."""

from __future__ import annotations

from killscreen.game import GameDef
from killscreen.text import tile_position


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
