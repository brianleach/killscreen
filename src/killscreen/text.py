"""Compact text observations rendered from RAM + video RAM for LLM distillation."""

from __future__ import annotations

import re

from killscreen.game import GameDef


def tile_position(game: GameDef, x: int, y: int) -> tuple[int, int]:
    assert game.text is not None
    col = (x >> 3) + game.text.tile_x_offset
    row = (y >> 3) + game.text.tile_y_offset
    return col, row


def render_state(game: GameDef, state: dict[str, int], vram: bytes) -> str:
    """Render the maze grid and a compact status line from RAM state."""
    spec = game.text
    if spec is None:
        raise ValueError(f"game {game.name!r} has no [text] section")
    if len(vram) < spec.vram_bytes:
        raise ValueError(f"expected {spec.vram_bytes} VRAM bytes, got {len(vram)}")

    grid: list[list[str]] = []
    for r in range(spec.grid_height):
        row: list[str] = []
        vram_row = r + spec.grid_row_offset
        for c in range(spec.grid_width):
            tile = vram[c * spec.grid_stride + vram_row]
            if tile == spec.dot_tile:
                row.append(spec.dot_glyph)
            elif tile == spec.energizer_tile:
                row.append(spec.energizer_glyph)
            elif tile == spec.empty_tile or tile in spec.extra_empty_tiles:
                row.append(spec.empty_glyph)
            else:
                row.append(spec.wall_glyph)
        grid.append(row)

    status = []
    if "pacman_x" in state and "pacman_y" in state:
        col, row = tile_position(game, state["pacman_x"], state["pacman_y"])
        if 0 <= row < spec.grid_height and 0 <= col < spec.grid_width:
            grid[row][col] = spec.pacman_glyph
        status.append(f"pacman=({col},{row})")

    for ghost in game.ghosts:
        gx = state.get(f"{ghost.name}_x")
        gy = state.get(f"{ghost.name}_y")
        if gx is None or gy is None:
            continue
        col, row = tile_position(game, gx, gy)
        glyph = spec.ghost_glyphs[ghost.name]
        gstate = state.get(f"{ghost.name}_state", 0)
        frightened = state.get(f"{ghost.name}_frightened", 0)
        if gstate != 0:
            shown = spec.eyes_glyph
            label = "eyes"
        elif frightened:
            shown = glyph.lower() if spec.frightened_lowercase else glyph
            label = "frightened"
        else:
            shown = glyph
            label = "normal"
        if 0 <= row < spec.grid_height and 0 <= col < spec.grid_width:
            grid[row][col] = shown
        status.append(f"{ghost.name}=({col},{row}):{label}")

    for key in ("dots_remaining", "level", "lives", "score"):
        if key in state:
            status.append(f"{key}={state[key]}")

    maze = "\n".join("".join(row) for row in grid)
    return f"maze:\n{maze}\nstatus: {' '.join(status)}"


def action_instructions(game: GameDef) -> str:
    """The instruction header shared by single-turn and multi-turn prompts."""
    actions = ", ".join(game.action_names())
    return (
        f"You are playing {game.display_name}. "
        f"Choose Pac-Man's next action from: {actions}. "
        "Reply with the action name only."
    )


def action_prompt(game: GameDef, state: dict[str, int], vram: bytes) -> str:
    """The full user prompt: instructions, action list, then the state."""
    return f"{action_instructions(game)}\n\n{render_state(game, state, vram)}"


def parse_action(answer: str, actions: list[str]) -> str | None:
    """Extract an action name from a model reply, or None if none appears."""
    text = answer.strip().lower()
    if text in actions:
        return text
    for action in actions:
        if re.search(rf"\b{re.escape(action)}\b", text):
            return action
    return None
