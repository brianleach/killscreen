import dataclasses
import os

import pytest

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.maze import dot_distance

GAME = resolve_game("pacman")
TEXT = GAME.text
WALL = 0xD0


def _vram(rows):
    """Video RAM holding `rows` at the top left of the maze, walls elsewhere."""
    vram = bytearray([WALL] * TEXT.vram_bytes)
    tiles = {".": TEXT.dot_tile, "o": TEXT.energizer_tile, " ": TEXT.empty_tile, "#": WALL}
    for r, line in enumerate(rows):
        for c, glyph in enumerate(line):
            vram[c * TEXT.grid_stride + r + TEXT.grid_row_offset] = tiles[glyph]
    return bytes(vram)


def _at(col, row):
    return {
        "pacman_x": (col - TEXT.tile_x_offset) * 8 + 4,
        "pacman_y": (row - TEXT.tile_y_offset) * 8 + 4,
    }


def test_distance_follows_the_corridors():
    vram = _vram(["     ", " ### ", " #.# ", " # # ", "     "])
    assert dot_distance(GAME, _at(2, 0), vram) == 10
    assert dot_distance(GAME, _at(2, 3), vram) == 1
    assert dot_distance(GAME, _at(2, 2), vram) == 0


def test_energizers_count_and_the_tunnel_joins_the_edges():
    vram = _vram([" " * (TEXT.grid_width - 1) + "o"])
    assert dot_distance(GAME, _at(0, 0), vram) == 1


def test_no_distance_without_a_reachable_dot_or_off_the_grid():
    vram = _vram(["  #."])
    assert dot_distance(GAME, _at(0, 0), vram) is None
    assert dot_distance(GAME, _at(2, 0), vram) is None
    assert dot_distance(GAME, _at(-1, 0), vram) is None


def test_dot_distance_reward_needs_the_tilemap():
    reward = dataclasses.replace(GAME.reward, dot_distance_scale=1.0)
    with pytest.raises(ValueError, match="needs \\[text\\]"):
        KillscreenEnv(dataclasses.replace(GAME, reward=reward, text=None))


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_env_pays_for_moving_towards_the_nearest_dot():
    reward = dataclasses.replace(
        GAME.reward, score_scale=0.0, death_penalty=0.0, dot_distance_scale=1.0
    )
    env = KillscreenEnv(
        dataclasses.replace(GAME, reward=reward),
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
    )
    left, right = 3, 4
    try:
        _, info = env.reset(seed=0)
        assert "dot_distance" in env.last_state
        assert "dot_distance" not in info
        for _ in range(12):
            env.step(left)
        paid = []
        # Back over the eaten dots: first away from the nearest dot, then towards the next.
        for _ in range(24):
            before = env.last_state
            _, r, *_ = env.step(right)
            after = env.last_state
            if before["dots_remaining"] == after["dots_remaining"]:
                assert r == before["dot_distance"] - after["dot_distance"]
                paid.append(r)
    finally:
        env.close()
    assert -1.0 in paid and 1.0 in paid
