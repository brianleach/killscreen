"""Synthetic smoke test for the validation harness.

Uses a tiny made-up board, never the real Pac-Man maze. Requires the PyO3 module built from
sim/py (see sim/validation/README.md).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("killscreen_sim")
import killscreen_sim  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import validate  # noqa: E402

SIM_CLASS = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)


def test_synthetic_board_smoke() -> None:
    board_text = (HERE / "synthetic_board.json").read_text()
    board = json.loads(board_text)
    sim = SIM_CLASS(board_text, 21)
    state = validate._sim_state(sim)

    assert state["level"] == 20
    assert state["lives"] == 3
    assert state["score"] == 0
    assert state["dots_eaten"] == 0
    assert state["dots_remaining"] == 5
    assert [state["pacman"]["x"], state["pacman"]["y"]] == board["pacman_start"]
    for index, start in enumerate(board["ghost_starts"]):
        assert [state["ghosts"][index]["x"], state["ghosts"][index]["y"]] == start

    result = validate._step_result(sim, 0)
    assert "events" in result and "done" in result
    after = validate._sim_state(sim)
    assert after["frame"] == state["frame"] + 1


def test_board_mapping_on_synthetic_tilemap() -> None:
    # 6 columns by 4 rows; columns are stored at stride 4 with no row offset.
    width, height, stride = 6, 4, 4
    vram = bytearray(width * stride)
    for col in range(width):
        for row in range(height):
            vram[col * stride + row] = 0xCE  # wall
    # Row 0: open floor under the house exit.
    for col in range(1, 5):
        vram[col * stride + 0] = 0x40
    # Row 1: walls with door tiles in the center columns.
    for col in range(1, 5):
        vram[col * stride + 1] = 0xD0
    # Row 2: two house interior tiles.
    vram[2 * stride + 2] = 0xFC
    vram[3 * stride + 2] = 0xFD
    # Row 3: dots, an energizer and floor.
    vram[1 * stride + 3] = 0x10
    vram[2 * stride + 3] = 0x14
    vram[4 * stride + 3] = 0x40

    spec = {
        "grid_stride": stride,
        "grid_width": width,
        "grid_height": height,
        "grid_row_offset": 0,
        "tile_x_offset": 0,
        "tile_y_offset": 0,
    }
    state = {
        "pacman_x": 28,
        "pacman_y": 12,
        "blinky_x": 36,
        "blinky_y": 4,
        "pinky_x": 4,
        "pinky_y": 4,
        "inky_x": 36,
        "inky_y": 20,
        "clyde_x": 4,
        "clyde_y": 20,
    }
    board = validate.board_from_maze(bytes(vram), state, spec)

    assert board["width"] == width and board["height"] == height
    assert board["ghost_house"] == {
        "door": [3, 1],
        "exit": [3, 0],
        "min": [2, 2],
        "max": [3, 2],
    }
    tiles = board["tiles"]
    assert tiles[1 * width + 2] == "door"
    assert tiles[1 * width + 3] == "door"
    assert tiles[2 * width + 2] == "house"
    assert tiles[2 * width + 3] == "house"
    assert tiles[3 * width + 1] == "dot"
    assert tiles[3 * width + 2] == "energizer"
    assert tiles[3 * width + 4] == "floor"
    assert board["pacman_start"] == [28, 12]
    assert board["ghost_starts"][2] == [36, 20]
    assert board["tunnel"]["row"] == 14
    assert board["scatter_targets"][0] == [2, -4]
