import os
from pathlib import Path

import numpy as np
import pytest

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.features import MazeView, feature_count
from killscreen.pacman_ahead import DOWN, LEFT, RIGHT, UP
from killscreen.pacman_turns import (
    BACK_LATE,
    EACH,
    EYES,
    MISS,
    MISSED,
    TurnsView,
    turns_feature_count,
)

GAME = resolve_game("pacman")
TEXT = GAME.text
NAMES = [ghost.name for ghost in GAME.ghosts]
WALL = 0xD0
OLD = feature_count(GAME)
RING = ["        ", " ###### ", " ###### ", " ###### ", "        "]
# Two rings side by side: every junction has a way straight on.
RINGS = ["             ", " ##### ##### ", " ##### ##### ", " ##### ##### ", "             "]
BLUE = 28


def _vram(rows):
    vram = bytearray([WALL] * TEXT.vram_bytes)
    tiles = {".": TEXT.dot_tile, " ": TEXT.empty_tile, "#": WALL}
    for r, line in enumerate(rows):
        for c, glyph in enumerate(line):
            vram[c * TEXT.grid_stride + r + TEXT.grid_row_offset] = tiles[glyph]
    return bytes(vram)


def _picture(eyes):
    return (BLUE if eyes is None else 32 + 2 * EYES.index(eyes)) << 2


def _state(looks=None, **where):
    """Live play with everyone in the middle of a (column, row, pixels left, pixels down) tile;
    ghosts left out are eyes. `looks` is the way each ghost's eyes show."""
    state = dict.fromkeys(GAME.state_keys(), 0) | {"level_substate": 3, "dots_remaining": 100}
    state["mode_timer"] = 1000
    for name in ("pacman", *NAMES):
        col, row, left, down = (*where.get(name, (0, 0)), 0, 0)[:4]
        state[f"{name}_x"] = (col - TEXT.tile_x_offset) * 8 + 4 + left
        state[f"{name}_y"] = (row - TEXT.tile_y_offset) * 8 + 4 + down
        if name not in where and name != "pacman":
            state[f"{name}_state"] = 1
    for name, eyes in (looks or {}).items():
        state[f"{name}_sprite"] = _picture(eyes)
    return state


def _view(rows, *states):
    """The view after these states, and the values by way at the last."""
    vram = _vram(rows)
    view = TurnsView(GAME, vram)
    for state in states:
        seen = view.observe(state, vram)
    assert len(seen) == turns_feature_count(GAME)
    ways = seen[OLD : OLD + 4 * EACH].reshape(4, EACH)
    return view, dict(zip(("up", "down", "left", "right"), ways, strict=True))


def test_the_eyes_are_read_from_the_pictures():
    for way in EYES:
        view, _ = _view(RING, _state({"pinky": way}, pinky=(4, 0)))
        assert view.eyes["pinky"] == way
    assert _view(RING, _state({"pinky": None}, pinky=(4, 0)))[0].eyes["pinky"] == -1


def test_blinky_and_pacman_swap_pictures_while_an_energizer_works():
    state = _state({"pacman": LEFT, "blinky": None}, blinky=(4, 0))
    state["blinky_sprite"] = 44 << 2  # Pac-Man's own
    assert _view(RING, state)[0].eyes["blinky"] == LEFT


@pytest.mark.parametrize(
    ("moved", "eyes", "way", "out"),
    [
        ((-2, 0), DOWN, LEFT, DOWN),  # coming up to the middle
        ((2, 0), LEFT, LEFT, -1),  # just past it: the eyes may be behind
        ((2, 0), DOWN, LEFT, -1),
        ((4, 0), DOWN, LEFT, DOWN),
        ((4, 0), LEFT, LEFT, LEFT),
        ((3, 0), RIGHT, LEFT, -1),  # no ghost turns back by itself
        ((2, 0), None, LEFT, -1),
        ((0, 0), DOWN, DOWN, -1),  # at the middle they show the way it goes now
    ],
)
def test_the_eyes_show_the_turn_at_the_next_middle(moved, eyes, way, out):
    before = _state({"blinky": eyes}, blinky=(4, 0, moved[0] - 4))
    view, _ = _view(RING, before, _state({"blinky": eyes}, blinky=(4, 0, *moved)))
    assert view._course(view.now, before, "blinky") == (way, out)


def test_a_ghost_not_seen_moving_goes_where_its_eyes_show():
    # As on the first step of a game: the maze view would not know.
    view, _ = _view(RING, _state({"blinky": RIGHT}, blinky=(4, 0, -3)))
    assert view.facing["blinky"] == 4
    # Eyes across the lane tell of a turn at the middle ahead, here on its right.
    view, _ = _view(RING, _state({"blinky": DOWN}, blinky=(4, 0, 3)))
    assert view.facing["blinky"] == 4 and view.leaving["blinky"] == DOWN


def test_what_it_did_before_a_jump_is_forgotten():
    before = _state({"blinky": RIGHT}, blinky=(6, 4, 2))
    view, _ = _view(RING, before, _state({"blinky": LEFT}, blinky=(1, 0, 2)))
    assert view.facing["blinky"] == 3


def test_a_ghost_turns_where_its_eyes_look_whatever_the_rules_say():
    # Blinky comes to the junction at (6, 0); by the rules he goes straight on to Pac-Man.
    def after(eyes):
        view, _ = _view(
            RINGS,
            _state({"blinky": eyes}, pacman=(1, 0), blinky=(6, 0, 3)),
            _state({"blinky": eyes}, pacman=(1, 0), blinky=(6, 0, 1)),
        )
        ghosts, _ = view._ghosts(view.now, view._tile((1, 0)), RIGHT)
        assert ghosts.next[0, 0] == view._tile((6, 0)) and ghosts.way[0, 0] == RIGHT
        return ghosts.out[0, 0]

    assert after(None) == RIGHT
    assert after(DOWN) == DOWN


def test_a_known_turn_makes_the_other_ways_far():
    at = {"blinky": (6, 0, 1)}
    states = [_state({"blinky": DOWN}, pacman=(1, 0), blinky=(6, 0, 3))]
    view, _ = _view(RINGS, *states, _state({"blinky": DOWN}, pacman=(1, 0), **at))
    reach = view._ghost_reach("blinky", (6, 0))
    assert reach[view._tile((6, 1))] == 1 and reach[view._tile((6, 0))] == 0
    assert reach[view._tile((5, 0))] > 10


def test_a_ghost_told_to_turn_back_does_so_at_the_next_middle():
    # The clock changed at 1620, two frames ago, and Blinky is 5 pixels past a middle.
    for timer, back in ((1622, 1), (1632, 0)):
        states = [_state({"blinky": LEFT}, blinky=(4, 0, left)) for left in (-1, 3, -3)]
        states = [state | {"mode_timer": timer} for state in states]
        states[2]["blinky_x"] += 8
        view, _ = _view(RING, *states)
        ghosts, _ = view._ghosts(view.now, 0, RIGHT)
        assert ghosts.back[0, 0] == back


def test_blinky_does_not_hurry_while_clyde_is_at_home():
    # Right behind Pac-Man, and faster than him only in a hurry.
    def caught(**more):
        states = [
            _state({"blinky": RIGHT, "clyde": UP}, pacman=(4, 0), blinky=(5, 0, left), **more)
            | {"dots_remaining": 5}
            for left in (3, 1)
        ]
        return _view(RINGS, *states)[1]["right"][1] == 0

    assert caught(clyde=(12, 4))
    assert not caught()


def test_a_missed_turn_costs_what_going_straight_on_would():
    # He goes right, over the junction at (6, 0). Blinky waits down the lane straight on.
    states = [
        _state({"blinky": LEFT}, pacman=(6, 0, left), blinky=(2, 0, ghost))
        for left, ghost in ((3, -3), (-1, 1))
    ]
    _, ways = _view(RINGS, *states)
    straight, down = ways["right"], ways["down"]
    assert straight[4] == 0 and down[4] > 0
    # One pixel past the middle, four are left.
    assert down[5] == pytest.approx(down[4] * (1 - MISSED[4]))


def test_later_turns_are_missed_too():
    view, _ = _view(RINGS, _state(pacman=(0, 2)))
    tree = view._tree(view._tile((0, 2)), None)
    alive = np.ones(len(tree.runs.tile), dtype=bool)
    assert view._chances(tree, alive).tolist() == [1, 1]
    # Only the runs that turn down into the lane in the middle live to the end.
    turned = (tree.origin == view._tile((6, 0))) & (tree.runs.tile == view._tile((6, 1)))
    alive[tree.runs.steps[-1]] = turned[tree.runs.path].any(axis=0)
    assert view._chances(tree, alive).tolist() == [1 - MISS, 0]


def test_a_turn_back_may_come_a_step_late():
    # Blinky comes to meet Pac-Man, who can still get away if he turns back at once.
    def back(gap):
        states = [
            _state({"blinky": LEFT}, pacman=(6, 0, mine), blinky=(6 - gap, 0, his))
            for mine, his in ((3, -4), (-1, 0))
        ]
        return _view(RINGS, *states)[1]["left"][4:].tolist()

    assert back(2) == [1, 1 - BACK_LATE]
    assert back(3) == [1, 1]


def test_off_the_screen_the_tunnel_is_five_tiles_long():
    rows = ["#" * 28] * 14 + [" " * 28] + ["#" * 28] * 16
    view, _ = _view(rows, _state(pacman=(27, 14)))
    left, right = view._tile((27, 14)), view._tile((0, 14))
    x = view.now["pacman_x"]
    assert view._through_tunnel(left, LEFT, x) == 36 and view._through_tunnel(left, RIGHT, x) == 5
    assert view._through_tunnel(right, RIGHT, 20) == 37
    assert view._through_tunnel(right, LEFT, 20) == 4
    # A ghost half way between the mouths, coming out on the right.
    state = _state({"pinky": LEFT}, pinky=(27, 14))
    view, _ = _view(rows, state | {"pinky_x": 252}, state | {"pinky_x": 0})
    ghosts, _ = view._ghosts(view.now, 0, RIGHT)
    assert (ghosts.tile[0, 1], ghosts.next[0, 1], ghosts.part[0, 1]) == (left, right, 0.5)


def test_only_a_ghost_going_along_the_tunnel_is_between_its_mouths():
    rows = [" " * 28] + ["#" * 28] * 13 + [" " * 28] + ["#" * 28] * 16
    # Off the screen at a mouth, blue and not seen moving: its way is not known.
    view, _ = _view(rows, _state({"pinky": None}, pinky=(27, 14)) | {"pinky_x": 252})
    ghosts, _ = view._ghosts(view.now, 0, RIGHT)
    assert ghosts.tile[0, 1] == ghosts.next[0, 1] == view._tile((27, 14))
    # Parked above the maze, where x is off the screen too.
    view, _ = _view(rows, _state({"pinky": LEFT}, pinky=(0, 0)) | {"pinky_x": 0, "pinky_y": 0})
    ghosts, _ = view._ghosts(view.now, 0, RIGHT)
    assert not view.mouth[[ghosts.tile[0, 1], ghosts.next[0, 1]]].any()


def test_a_ghost_with_a_wall_behind_it_starts_from_its_own_tile():
    # Not seen moving, below the middle of a tile in the top lane: it counts as going up.
    view, _ = _view(RING, _state({"blinky": None}, blinky=(4, 0, 0, 2)))
    ghosts, _ = view._ghosts(view.now, 0, RIGHT)
    assert view.facing["blinky"] == 1
    assert ghosts.tile[0, 0] == ghosts.next[0, 0] == view._tile((4, 0))


def test_the_maze_is_whole_again_if_a_tree_cannot_be_made(monkeypatch):
    view, _ = _view(RINGS, _state(pacman=(6, 0)))
    ways = view.ways.copy()
    monkeypatch.setattr(view, "_runs_from", lambda start: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        view._tree(view._tile((6, 0)), DOWN)
    assert np.array_equal(view.ways, ways)


@pytest.mark.parametrize(
    "stopped", [{"level_substate": 2}, {"death_flag": 1}, {"dots_remaining": 0}]
)
def test_while_play_is_stopped_only_the_eyes_are_seen(stopped):
    state = _state({"blinky": LEFT}, pacman=(4, 0), blinky=(4, 4)) | stopped
    vram = _vram(RING)
    more = TurnsView(GAME, vram).observe(state, vram)[OLD:]
    assert np.flatnonzero(more).tolist() == [4 * EACH + 2]


def test_the_values_are_the_same_to_the_last_bit():
    """The made-up games of the ahead view's fixture, with a random picture for every ghost.
    Trained nets depend on these values, so a change here means training again."""
    folder = Path(__file__).parent / "fixtures"
    games, saved = np.load(folder / "pacman_ahead.npz"), np.load(folder / "pacman_turns.npz")
    keys, vram = games["keys"].tolist(), games["vram"]
    slots = [f"{name}_sprite" for name in (*NAMES, "pacman")]
    view = TurnsView(GAME, vram[0].tobytes())
    for row, state in enumerate(games["states"].tolist()):
        if games["first"][row]:
            view.forget()
        pictures = dict(zip(slots, saved["pictures"][row].tolist(), strict=True))
        seen = view.observe(dict(zip(keys, state, strict=True)) | pictures, vram[row].tobytes())
        assert seen.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_a_ghost_it_cannot_place_leaves_the_maze_view_alone():
    vram, state = _vram(RING), _state({"blinky": None}, pacman=(4, 0), blinky=(4, 4))
    seen = TurnsView(GAME, vram).observe(state, vram)[:68]
    assert np.array_equal(seen, MazeView(GAME, vram).observe(state, vram)[:68])


def test_other_games_have_no_such_view():
    with pytest.raises(ValueError, match="blinky_sprite"):
        KillscreenEnv("mspacman", obs_mode="maze_turns")


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_eyes_of_a_real_game_show_where_the_ghosts_turn():
    """Every turn a ghost makes was shown on the step before it, 3 to 7 pixels ahead."""
    env = KillscreenEnv("pacman", obs_mode="maze_turns", start_delay_max_frames=0)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        view = env._maze_view
        assert view.facing["blinky"] == 3
        told = turns = 0
        for step in range(400):
            before = dict(view.leaving), dict(view.facing)
            env.step(step // 6 % 5)
            state = env.last_state
            if state["level_substate"] != 3 or state["death_flag"] or state["energizer_timer"]:
                break
            for name in NAMES:
                way, was = view.facing[name], before[1][name]
                if before[0][name] >= 0 and was and way != was and state["mode_timer"] < 420:
                    turns += 1
                    told += way == (1, 3, 2, 4)[before[0][name]]
        assert turns > 5 and told >= 0.9 * turns
    finally:
        env.close()
