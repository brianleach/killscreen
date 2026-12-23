import os

import numpy as np
import pytest

from killscreen.dkong_route import distance_left
from killscreen.env import KillscreenEnv, resolve_game
from killscreen.features import (
    DkongLevelsView,
    DkongView,
    DkongWideView,
    MazeView,
    dkong_feature_count,
    dkong_levels_feature_count,
    dkong_wide_feature_count,
    feature_count,
    heading,
)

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


def test_the_view_follows_a_level_to_another_maze():
    first = _vram([" ....", "#####", "#####"])
    second = _vram(["#####", " ....", "####."])
    ready = _vram(["#####", " .#..", "####."])
    empty = _vram(["     ", "     ", "     "])
    here = _state(pacman=(1, 1)) | {"level": 1}
    view = MazeView(GAME, first)
    view.observe(_state(pacman=(1, 0)), first)
    # A board without dots changes nothing; one that has them does, before and after the
    # text over part of its floor goes away.
    view.observe(here, empty)
    assert view.number.keys() == MazeView(GAME, first).number.keys()
    for vram in (ready, second):
        seen = view.observe(here, vram)
        assert np.array_equal(seen, MazeView(GAME, vram).observe(here, vram))
    assert seen[LEFT][7] == pytest.approx(5 / 30)
    # The text coming back, as after a lost life, does not cut the maze in two.
    view.observe(here, ready)
    assert view.number.keys() == MazeView(GAME, second).number.keys()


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


DKONG = resolve_game("dkong")
# Where the parts of the dkong view start.
MARIO, ROUTE, LADDER, RIGHT_OF, LEFT_OF, ABOVE, ON_LADDER, OVERHEAD, NEAR, FIRES = (
    6,
    15,
    23,
    28,
    42,
    56,
    66,
    76,
    86,
    101,
)
SPEED = slice(MARIO + 6, MARIO + 8)


def _dkong_state(x=100, y=240, barrels=(), fireballs=(), **fields):
    state = dict.fromkeys(DKONG.state_keys(), 0)
    state |= {"mario_x": x, "mario_y": y, "mario_alive": 1, "step": 12, "lives": 3, "screen": 1}
    for name, things in (("barrel", barrels), ("fireball", fireballs)):
        for i, (tx, ty) in enumerate(things):
            state |= {f"{name}_{i}_status": 1, f"{name}_{i}_x": tx, f"{name}_{i}_y": ty}
    return state | fields


def _near(values):
    return pytest.approx(values, abs=1e-6)


def test_dkong_view_says_where_mario_is_on_the_way_up():
    fields = {"bonus_left": 40, "oil_lit": 1, "difficulty": 2, "mario_hammer": 1}
    seen = DkongView().observe(_dkong_state(**fields))
    assert len(seen) == dkong_feature_count() == FIRES + 10
    assert seen[:MARIO].tolist() == [1, 0, 0, 0, 0, 0]
    assert seen[MARIO:ROUTE].tolist() == _near([100 / 255, 0, 0, 0, 0, 0, 0, 0, 1])
    left = distance_left(_dkong_state()) / 620
    assert seen[ROUTE:LADDER].tolist() == _near([103 / 150, 1, 1, 0, left, 0.8, 1, 0.4])
    assert seen[LADDER:RIGHT_OF].tolist() == [1, 0, 0, 0, 0]
    assert not seen[RIGHT_OF:].any()


def test_dkong_view_says_how_far_up_which_kind_of_ladder_mario_is():
    # The last steps of a ladder are level with the girder above, but still on the ladder.
    full = DkongView().observe(_dkong_state(203, 213, mario_on_ladder=1))
    assert full[:MARIO].tolist() == [1, 0, 0, 0, 0, 0]
    assert full[LADDER:RIGHT_OF].tolist() == _near([0, 1, 0, 22 / 32, 2 / 40])
    foot = DkongView().observe(_dkong_state(203, 238, mario_on_ladder=1))
    assert foot[:MARIO].tolist() == [1, 0, 0, 0, 0, 0]
    broken = DkongView().observe(_dkong_state(107, 95, mario_on_ladder=1))
    assert broken[LADDER + 1 : LADDER + 3].tolist() == [0, 1]


def test_dkong_view_counts_jump_frames_only_in_the_air():
    fields = {"mario_jump_frames": 21, "mario_past_apex": 1}
    landed = DkongView().observe(_dkong_state(**fields))
    assert landed[MARIO + 3 : MARIO + 6].tolist() == [0, 0, 0]
    in_air = DkongView().observe(_dkong_state(**fields, mario_jumping=1))
    assert in_air[MARIO + 3 : MARIO + 6].tolist() == [1, 0.5, 1]


def test_dkong_view_shows_the_nearest_barrels_on_each_side_and_when_they_arrive():
    view = DkongView()
    view.observe(_dkong_state(98, 240, barrels=[(163, 238), (123, 239), (133, 239), (80, 240)]))
    seen = view.observe(
        _dkong_state(100, 240, barrels=[(160, 238), (120, 239), (130, 239), (80, 240)])
    )
    assert seen[SPEED].tolist() == [0.25, 0]
    # They close at 5 px a step: 3 of the barrel's and 2 of Mario's.
    assert seen[RIGHT_OF : RIGHT_OF + 7].tolist() == _near(
        [1, 20 / 120, 20 / 32, -0.5, 1, 4 / 30, -1 / 12]
    )
    assert seen[RIGHT_OF + 8] == pytest.approx(30 / 120)
    assert seen[LEFT_OF : LEFT_OF + 7].tolist() == _near([1, -20 / 120, -20 / 32, 0, 0, 1, 0])
    assert not seen[LEFT_OF + 7 : ABOVE].any()
    assert seen[NEAR : NEAR + 5].tolist() == _near([1, -20 / 60, 0, 0, 0])


def test_dkong_view_shows_barrels_above_and_over_both_columns():
    seen = DkongView().observe(_dkong_state(100, 240, barrels=[(203, 200), (100, 200), (100, 160)]))
    assert seen[ABOVE : ABOVE + 10].tolist() == _near([1, 1, -40 / 60, 0, 0, 1, 0, -40 / 60, 0, 0])
    assert seen[ON_LADDER : ON_LADDER + 10].tolist() == _near([1, 0.4, 0, 0, 0] + [0] * 5)
    assert seen[OVERHEAD : OVERHEAD + 10].tolist() == _near([1, 0.4, 0, -1, 0, 1, 0.8, 0, -1, 0])


def test_dkong_view_puts_a_barrel_coming_down_a_ladder_above_not_level():
    # At (203, 225) it is nearest the bottom girder, 15 px over Mario's head.
    view = DkongView()
    view.observe(_dkong_state(100, 240, barrels=[(203, 221)]))
    seen = view.observe(_dkong_state(100, 240, barrels=[(203, 225)]))
    assert seen[RIGHT_OF] == 0 and seen[ON_LADDER] == 1
    view.observe(_dkong_state(100, 240, barrels=[(200, 225)]))
    assert view.observe(_dkong_state(100, 240, barrels=[(203, 225)]))[RIGHT_OF] == 1


def test_dkong_view_shows_the_nearest_fireballs():
    seen = DkongView().observe(_dkong_state(fireballs=[(10, 240), (130, 234), (70, 240)]))
    assert seen[FIRES:].tolist() == _near([1, -0.5, 0, 0, 0, 1, 0.5, -0.1, 0, 0])


def test_dkong_view_does_not_take_a_reused_slot_for_a_fast_barrel():
    view = DkongView()
    view.observe(_dkong_state(barrels=[(70, 240)]))
    seen = view.observe(_dkong_state(barrels=[(120, 240)]))
    assert seen[RIGHT_OF : RIGHT_OF + 5].tolist() == _near([1, 20 / 120, 20 / 32, 0, 0])


@pytest.mark.parametrize(
    "change", [{"lives": 2}, {"screen": 4}, {"mario_alive": 0}], ids=["life", "screen", "dying"]
)
def test_dkong_view_measures_no_speed_across_a_fresh_start(change):
    view = DkongView()
    view.observe(_dkong_state(98, 240, barrels=[(123, 240)]) | change)
    seen = view.observe(_dkong_state(100, 240, barrels=[(120, 240)]))
    assert seen[SPEED].tolist() == [0, 0] and seen[RIGHT_OF + 3] == 0
    assert view.observe(_dkong_state(102, 240))[SPEED].tolist() == [0.25, 0]


def test_dkong_view_needs_dkong_fields():
    with pytest.raises(ValueError, match=r"no mario_x field"):
        KillscreenEnv("pacman", obs_mode="dkong")


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_env_gives_the_dkong_view_and_starts_each_game_afresh():
    env = KillscreenEnv("dkong", obs_mode="dkong", start_delay_max_frames=0)
    try:
        obs, _ = env.reset(seed=4)
        assert env.observation_space.contains(obs)
        for _ in range(3):
            moved = env.step(2)[0]
        assert env.observation_space.contains(moved)
        assert moved[SPEED][0] > 0
        assert env.reset(seed=4)[0][SPEED].tolist() == [0, 0]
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


ACTIONS = len(DKONG.actions)
# Where the parts of the wide view's added values start.
WIDE = dkong_feature_count()
KONG = WIDE + 3 + ACTIONS
DOING = KONG + 4
BEST = DOING + 3 * 13
OTHER = BEST + 17
HERE = OTHER + 17


def _wide(state, last_action=0):
    return DkongWideView(ACTIONS).observe(state, last_action)


def test_dkong_wide_view_starts_with_the_dkong_view():
    state = _dkong_state(100, 206, barrels=((160, 209), (90, 176)), fireballs=((60, 236),))
    wide = _wide(state)
    assert len(wide) == dkong_wide_feature_count(ACTIONS) == HERE + 9
    # The bottom girder has one ladder, so the other ladder's values are zeros.
    bottom = _wide(_dkong_state())
    assert len(bottom) == len(wide) and not bottom[OTHER:HERE].any()
    np.testing.assert_array_equal(wide[:WIDE], DkongView().observe(state))


def test_dkong_wide_view_gives_marios_jump_and_last_move_and_kongs_next_barrel():
    state = _dkong_state(mario_landing=2, mario_fell=1, mario_jump_dx=0xFF80)
    seen = _wide(state, last_action=3)[WIDE:KONG]
    assert list(seen) == [0.5, 1, -1, *(float(i == 3) for i in range(ACTIONS))]
    assert _wide(_dkong_state(mario_jump_dx=0x80))[WIDE + 2] == 1
    seen = _wide(_dkong_state(throw_wanted=1, next_barrel=0x81))
    assert list(seen[KONG:DOING]) == [1, 0, 1, 1]


def test_dkong_wide_view_says_what_the_barrels_shown_are_doing():
    fields = {"barrel_0_motion": 8, "barrel_1_motion": 5, "barrel_2_wild": 1}
    # Falling right of Mario, coming down the ladder at 115, and wild over his head.
    barrels = ((180, 209), (115, 190), (100, 150))
    seen = _wide(_dkong_state(100, 206, barrels=barrels, **fields))[DOING:BEST].reshape(13, 3)
    assert list(seen[0]) == list(seen[6]) == [1, 0, 0]
    assert list(seen[1]) == [0, 0, 1]
    assert list(seen[4]) == list(seen[8]) == [0, 1, 0]
    assert not seen[2:4].any()


def test_dkong_wide_view_says_when_barrels_pass_over_the_ladders_and_reach_mario():
    # At the foot of the ladder at 115: two barrels roll left on the girder above, one past it.
    barrels = ((155, 175), (195, 172), (100, 177))
    motion = {f"barrel_{i}_motion": 4 for i in range(3)}
    seen = _wide(_dkong_state(115, 206, barrels=barrels, **motion))
    climb = (206 - 174) / 1.75
    assert list(seen[BEST : BEST + 2]) == [1, 0]
    assert list(seen[BEST + 2 : BEST + 7]) == _near(
        [1, 10 / 60, 10 / 16, (10 - climb) / 16, 10 / 16]
    )
    assert list(seen[BEST + 7 : BEST + 9]) == _near([1, 20 / 60])
    assert not seen[BEST + 12 : OTHER].any()
    # All three pass over the ladder at 51, and later come back to Mario's girder.
    assert list(seen[[OTHER, OTHER + 1]]) == _near([1, -64 / 150])
    assert seen[OTHER + 3] == pytest.approx(49 / 4 / 60)
    assert seen[HERE + 1] == pytest.approx((100 - 28 + 56 + 115 - 44) / 4 / 60)


def test_dkong_wide_view_expects_no_arrival_of_wild_or_waiting_barrels():
    barrels = ((155, 175), (195, 172))
    fields = {"barrel_0_motion": 4, "barrel_0_wild": 1, "barrel_1_motion": 4, "barrel_1_status": 2}
    seen = _wide(_dkong_state(115, 206, barrels=barrels) | fields)
    assert seen[BEST + 2] == seen[OTHER + 2] == seen[HERE] == 0


# Where the parts of the levels view's added values start.
HARD = dkong_wide_feature_count(ACTIONS)
WILD = HARD + 6
DROP = WILD + 2 * 8


def _levels(state, last_action=0):
    return DkongLevelsView(ACTIONS).observe(state, last_action)


def test_dkong_levels_view_starts_with_the_wide_view_and_says_how_hard_the_level_is():
    state = _dkong_state(100, 206, barrels=((160, 209), (90, 176)), difficulty=4, level=7)
    seen = _levels(state | {"bonus_start": 80, "bonus_left": 78}, last_action=2)
    assert len(seen) == dkong_levels_feature_count(ACTIONS) == DROP + 3 * 8
    np.testing.assert_array_equal(seen[:HARD], _wide(state | {"bonus_left": 78}, 2))
    assert list(seen[HARD:WILD]) == _near([1, 78 / 80, 3 / 4, 0, 0, 1])


def test_dkong_levels_view_says_where_wild_barrels_will_land():
    # The first barrel of level 3 just off Kong's girder, and one a girder above Mario.
    fields = {"level": 3, "difficulty": 3, "barrel_1_speed": 0xFF, "barrel_1_speed_part": 0x80}
    fields |= {"barrel_0_speed_part": 233, "barrel_1_air": 4}
    fields |= {f"barrel_{i}_wild": 1 for i in range(2)}
    seen = _levels(_dkong_state(150, 238, barrels=((59, 79), (170, 212)), **fields))
    near, far = seen[WILD:DROP].reshape(2, 8)
    assert (near[0], near[1], near[7]) == (1, 0, -0.25)
    assert near[4] == pytest.approx((170 - 150 - 0.5 * 25) / 120, abs=0.03)
    assert (far[0], far[1]) == (1, pytest.approx(4 / 5))
    assert far[2] == pytest.approx(164 / 4 / 60, abs=0.03)
    assert far[4] == pytest.approx((206 - 150) / 120, abs=0.04)
    assert not _levels(_dkong_state(150, 238, barrels=((170, 212),)))[WILD:DROP].any()
    held = {"level": 3, "barrel_0_wild": 1, "barrel_0_status": 2}
    assert not _levels(_dkong_state(150, 238, barrels=((59, 77),), **held))[WILD:DROP].any()


def test_dkong_levels_view_says_when_barrels_may_come_down_each_ladder():
    # Mario on girder 1, with one barrel on its way down the ladder at 115 and one rolling
    # left above that has passed neither ladder.
    fields = {"barrel_0_motion": 5, "barrel_0_foot": 206, "barrel_1_motion": 4}
    seen = _levels(_dkong_state(100, 206, barrels=((115, 190), (155, 175)), **fields))
    near, far, none = seen[DROP:].reshape(3, 8)
    assert list(near[:3]) == _near([1, 15 / 150, 15 / 16])
    assert list(near[3:7]) == _near([10 / 60, 10 / 16, 1, 4 / 16])
    assert list(far[:3]) == _near([1, -49 / 150, -1])
    assert (far[5], far[6]) == (0, 0)
    assert not none.any()
    assert list(_levels(_dkong_state(100, 206))[DROP + 3 : DROP + 7]) == [1, 1, 0, 0]
