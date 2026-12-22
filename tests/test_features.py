import os

import numpy as np
import pytest

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.features import DkongView, MazeView, dkong_feature_count, feature_count, heading

GAME = resolve_game("pacman")
TEXT = GAME.text
WALL = 0xD0
# Values per direction: open, safe, room, junctions, dot, energizer, nearest hunter,
# dots in the room, then distance and edible closeness for each ghost.
EACH = 8 + 2 * len(GAME.ghosts)
UP, DOWN, LEFT, RIGHT = (slice(i * EACH, (i + 1) * EACH) for i in range(4))


def _vram(rows):
    vram = bytearray([WALL] * TEXT.vram_bytes)
    tiles = {".": TEXT.dot_tile, "o": TEXT.energizer_tile, " ": TEXT.empty_tile, "#": WALL}
    for r, line in enumerate(rows):
        for c, glyph in enumerate(line):
            vram[c * TEXT.grid_stride + r + TEXT.grid_row_offset] = tiles[glyph]
    return bytes(vram)


def _state(**where):
    """Everyone's (column, row); ghosts left out wait in their house as eyes."""
    state = dict.fromkeys(GAME.state_keys(), 0)
    for name in ("pacman", *(g.name for g in GAME.ghosts)):
        col, row = where.get(name, (0, 0))
        state[f"{name}_x"] = (col - TEXT.tile_x_offset) * 8 + 4
        state[f"{name}_y"] = (row - TEXT.tile_y_offset) * 8 + 4
        if name not in where and name != "pacman":
            state[f"{name}_state"] = 1
    return state


def test_a_ghost_closes_the_side_it_is_on_and_leaves_the_other_open():
    vram = _vram(["." + " " * 9 + "o"])
    seen = MazeView(GAME, vram).observe(_state(pacman=(5, 0), blinky=(8, 0)), vram)
    assert len(seen) == feature_count(GAME)
    assert not seen[UP].any() and not seen[DOWN].any()
    left, right = seen[LEFT], seen[RIGHT]
    assert left[0] == right[0] == 1
    assert left[1] == 0 and right[1] == 1
    assert left[2] == 0 and right[2] == pytest.approx(5 / 60)
    assert right[4] == pytest.approx(5 / 40) and left[5] == pytest.approx(5 / 40)
    assert left[8] == pytest.approx(2 / 30) and right[8] == pytest.approx(4 / 30)


def test_a_frightened_ghost_is_food_not_a_hunter():
    vram = _vram([" " * 11])
    state = _state(pacman=(5, 0), blinky=(8, 0)) | {"blinky_frightened": 1}
    seen = MazeView(GAME, vram).observe(state, vram)
    assert seen[LEFT][1] == 1
    assert seen[LEFT][9] == pytest.approx(1 - 2 / 30) and seen[LEFT][9] > seen[RIGHT][9]


def test_a_ghost_moving_away_must_go_round_to_come_back():
    vram = _vram([" " * 12, " " + "#" * 10 + " ", " " * 12])
    view = MazeView(GAME, vram)
    facing_us = view.observe(_state(pacman=(2, 0), blinky=(6, 0)), vram)[LEFT][8]
    moved = view.observe(_state(pacman=(2, 0), blinky=(7, 0)), vram)[LEFT][8]
    assert facing_us == pytest.approx(3 / 30)
    assert moved == pytest.approx((4 + 2 + 11 + 2 + 3) / 30)
    view.forget()
    assert view.observe(_state(pacman=(2, 0), blinky=(7, 0)), vram)[LEFT][8] < moved


def test_the_maze_view_needs_a_tilemap():
    with pytest.raises(ValueError, match=r"no \[text\] section"):
        KillscreenEnv("dkong", obs_mode="maze")


def test_heading_ignores_standing_still_and_jumps():
    moves = ((0, -4), (0, 4), (4, 0), (-4, 0))
    assert [heading(*move, 0) for move in moves] == [1, 2, 3, 4]
    assert heading(0, 0, 3) == 3
    assert heading(-200, 0, 3) == 3
    assert heading(24, 0, 1) == heading(0, 24, 1) == 1


def test_a_ghost_waiting_in_its_house_closes_nothing():
    vram = _vram([" " * 11])
    view = MazeView(GAME, vram)
    housed = view.observe(_state(pacman=(5, 0), blinky=(8, 2)), vram)
    assert housed[LEFT][1] == 1
    assert housed[4 * EACH] == 0
    parked = MazeView(GAME, vram).observe(_state(pacman=(5, 0), blinky=(-2, -1)), vram)
    assert parked[RIGHT][1] == 1
    assert parked[4 * EACH] == 0
    through_tunnel = MazeView(GAME, vram).observe(_state(pacman=(5, 0), blinky=(-1, 0)), vram)
    assert through_tunnel[4 * EACH] == 1


@pytest.mark.parametrize("field", ["lives", "level"])
def test_headings_are_unknown_after_a_lost_life_or_a_new_level(field):
    vram = _vram([" " * 11])
    view = MazeView(GAME, vram)
    view.observe(_state(pacman=(4, 0)), vram)
    assert view.observe(_state(pacman=(5, 0)), vram)[-5:].tolist() == [0, 0, 0, 1, 0]
    restarted = _state(pacman=(5, 0)) | {field: 2}
    assert view.observe(restarted, vram)[-5:].tolist() == [1, 0, 0, 0, 0]


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_env_gives_the_maze_view_and_starts_each_game_afresh():
    env = KillscreenEnv("pacman", obs_mode="maze")
    try:
        first, _ = env.reset(seed=4)
        assert env.observation_space.contains(first)
        for _ in range(30):
            obs = env.step(3)[0]
        assert env.observation_space.contains(obs)
        assert not np.array_equal(obs, first)
        assert np.array_equal(env.reset(seed=4)[0], first)
        assert env.render() is None
    finally:
        env.close()


def _dkong_state():
    game = resolve_game("dkong")
    state = dict.fromkeys(game.state_keys(), 0)
    state.update(
        mario_x=100,
        mario_y=200,
        mario_alive=1,
        mario_on_ladder=0,
        mario_jumping=0,
        mario_jump_frames=0,
        mario_past_apex=0,
        mario_hammer=0,
        lives=3,
        level=1,
        screen=1,
        bonus_start=50,
        bonus_left=40,
        difficulty=1,
        oil_lit=1,
        score=300,
        mode=3,
        barrel_0_status=1,
        barrel_0_x=120,
        barrel_0_y=180,
        ladder_pos_0_x=203,
        ladder_y0_0_y=219,
        ladder_y1_0_y=243,
    )
    return game, state


def test_dkong_view_packs_mario_barrels_and_ladders():
    game, state = _dkong_state()
    seen = DkongView(game).observe(state)
    assert len(seen) == dkong_feature_count(game) == 160
    assert seen[0] == pytest.approx(100 / 256)
    assert seen[1] == pytest.approx(200 / 256)
    barrel = 16
    assert seen[barrel : barrel + 4].tolist() == pytest.approx(
        [1.0, 0.5, 20 / 256, -20 / 256]
    )
    ladder = 16 + 40 + 20
    assert seen[ladder : ladder + 4].tolist() == pytest.approx(
        [1.0, 103 / 256, 19 / 256, 43 / 256]
    )


def test_dkong_view_needs_dkong_fields():
    with pytest.raises(ValueError, match=r"no mario_x field"):
        KillscreenEnv("pacman", obs_mode="dkong")


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_env_gives_the_dkong_view():
    env = KillscreenEnv("dkong", obs_mode="dkong", start_delay_max_frames=0)
    try:
        obs, _ = env.reset(seed=4)
        assert env.observation_space.contains(obs)
        assert obs.shape == (dkong_feature_count(env.game),)
        moved = env.step(2)[0]
        assert env.observation_space.contains(moved)
        assert not np.array_equal(obs, moved)
    finally:
        env.close()


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
@pytest.mark.parametrize("render_mode", [None, "rgb_array"])
def test_the_dkong_view_fetches_the_screen_only_to_render_it(render_mode):
    env = KillscreenEnv("dkong", obs_mode="dkong", render_mode=render_mode)
    try:
        env.reset(seed=4)
        fetched = []
        step = env._bridge.step
        env._bridge.step = lambda *args, **kw: fetched.append(step(*args, **kw)) or fetched[-1]
        env.step(2)
        [(_, pixels, _)] = fetched
        if render_mode is None:
            assert pixels is None and env.render() is None
        else:
            assert env.render().shape == (256, 224, 3) and env.render().any()
    finally:
        env.close()
