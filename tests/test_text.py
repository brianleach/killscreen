import os
from pathlib import Path

import pytest

from killscreen.game import load_game
from killscreen.text import action_prompt, parse_action, render_state

PACMAN_TOML = Path(__file__).resolve().parents[1] / "games" / "pacman.toml"


def test_parse_action():
    actions = ["noop", "up", "down", "left", "right"]
    assert parse_action("right", actions) == "right"
    assert parse_action("  Right\n", actions) == "right"
    assert parse_action("The best action is up.", actions) == "up"
    assert parse_action("I would go left now", actions) == "left"
    assert parse_action("", actions) is None
    assert parse_action("dance", actions) is None
    # "noop" must not match inside another word.
    assert parse_action("nooping around", actions) is None


def _pacman_vram(dots: int = 244) -> bytes:
    spec = load_game(PACMAN_TOML).text
    assert spec is not None
    vram = bytearray([spec.empty_tile] * spec.vram_bytes)
    placed = 0
    for c in range(spec.grid_width):
        for r in range(spec.grid_row_offset, spec.grid_row_offset + spec.grid_height):
            if placed >= dots:
                break
            if (c + r) % 3 == 0:
                tile = spec.energizer_tile if placed < 4 else spec.dot_tile
                vram[c * spec.grid_stride + r] = tile
                placed += 1
    return bytes(vram)


def _state(**kw):
    base = {
        "pacman_x": 0x80,
        "pacman_y": 0xC4,
        "blinky_x": 0x80,
        "blinky_y": 0x64,
        "blinky_state": 0,
        "blinky_frightened": 0,
        "pinky_x": 0x80,
        "pinky_y": 0x7C,
        "pinky_state": 0,
        "pinky_frightened": 0,
        "inky_x": 0x90,
        "inky_y": 0x7C,
        "inky_state": 0,
        "inky_frightened": 0,
        "clyde_x": 0x70,
        "clyde_y": 0x7C,
        "clyde_state": 0,
        "clyde_frightened": 0,
        "dots_remaining": 244,
        "level": 0,
        "lives": 3,
        "score": 0,
    }
    base.update(kw)
    return base


def test_render_state_places_actors_and_glyphs():
    game = load_game(PACMAN_TOML)
    vram = _pacman_vram()
    text = render_state(game, _state(), vram)
    lines = text.splitlines()
    grid = lines[1 : 1 + 31]
    assert len(grid) == 31
    assert all(len(row) == 28 for row in grid)
    # Pac-Man at tile (14, 23); Blinky at (14, 11); Pinky at (14, 14).
    assert grid[23][14] == "@"
    assert grid[11][14] == "B"
    assert grid[14][14] == "P"
    assert "pacman=(14,23)" in lines[-1]
    assert "blinky=(14,11):normal" in lines[-1]
    assert "dots_remaining=244" in lines[-1]


def test_render_state_frightened_and_eyes_glyphs():
    game = load_game(PACMAN_TOML)
    vram = _pacman_vram()
    state = _state(blinky_frightened=1, pinky_state=1)
    text = render_state(game, state, vram)
    grid = text.splitlines()[1 : 1 + 31]
    assert grid[11][14] == "b"
    assert grid[14][14] == "x"
    assert "blinky=(14,11):frightened" in text
    assert "pinky=(14,14):eyes" in text


def test_action_prompt_lists_actions():
    game = load_game(PACMAN_TOML)
    prompt = action_prompt(game, _state(), _pacman_vram())
    assert "noop, up, down, left, right" in prompt
    assert prompt.endswith("score=0")


@pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)
def test_text_env_matches_real_game():
    from gymnasium.utils.env_checker import check_env

    from killscreen.env import KillscreenEnv

    env = KillscreenEnv("pacman", obs_mode="text", sticky_action_prob=0.0, start_delay_max_frames=0)
    try:
        obs, info = env.reset(seed=0)
        assert isinstance(obs, str)
        assert env.observation_space.contains(obs)
        assert "@" in obs
        assert "dots_remaining=244" in obs
        obs2, _, _, _, info2 = env.step(4)
        assert obs2 != obs
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_pacman_definition_has_text_section():
    game = load_game(PACMAN_TOML)
    assert game.text is not None
    assert (game.text.grid_width, game.text.grid_height) == (28, 31)
    assert set(game.text.ghost_glyphs) == {"blinky", "pinky", "inky", "clyde"}
    assert game.text.vram_bytes == 28 * 32


def test_text_spec_validation(tmp_path):
    from killscreen.game import GameDefError

    base = PACMAN_TOML.read_text()
    bad = base.replace(
        'ghost_glyphs = { blinky = "B", pinky = "P", inky = "I", clyde = "C" }',
        'ghost_glyphs = { blinky = "B" }',
    )
    assert bad != base
    p = tmp_path / "bad.toml"
    p.write_text(bad)
    with pytest.raises(GameDefError, match="ghost_glyphs"):
        load_game(p)
