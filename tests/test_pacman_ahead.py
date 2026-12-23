import os
from pathlib import Path

import numpy as np
import pytest

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.features import feature_count
from killscreen.pacman_ahead import (
    AHEAD,
    CORNERS,
    DOWN,
    FRIGHTENED,
    LEAST,
    LEFT,
    RIGHT,
    SPEEDS,
    UP,
    WIDE,
    AheadView,
    Look,
    _from_level,
    ahead_feature_count,
    phase_ends,
)

GAME = resolve_game("pacman")
TEXT = GAME.text
WALL = 0xD0
OLD = feature_count(GAME)
# A ring of 22 tiles, so every run goes round and none ends at a wall.
RING = ["        ", " ###### ", " ###### ", " ###### ", "        "]


def _vram(rows):
    vram = bytearray([WALL] * TEXT.vram_bytes)
    tiles = {".": TEXT.dot_tile, "o": TEXT.energizer_tile, " ": TEXT.empty_tile, "#": WALL}
    for r, line in enumerate(rows):
        for c, glyph in enumerate(line):
            vram[c * TEXT.grid_stride + r + TEXT.grid_row_offset] = tiles[glyph]
    return bytes(vram)


def _state(**where):
    """Everyone's (column, row) in live play; ghosts left out are eyes."""
    state = dict.fromkeys(GAME.state_keys(), 0) | {"level_substate": 3, "dots_remaining": 100}
    for name in ("pacman", *(g.name for g in GAME.ghosts)):
        col, row = where.get(name, (0, 0))
        state[f"{name}_x"] = (col - TEXT.tile_x_offset) * 8 + 4
        state[f"{name}_y"] = (row - TEXT.tile_y_offset) * 8 + 4
        if name not in where and name != "pacman":
            state[f"{name}_state"] = 1
    return state


def _look(rows, state, facing=None):
    """The new values by way, and the two about the clock. `facing`: view ways, 1-4."""
    vram = _vram(rows)
    view = AheadView(GAME, vram)
    view.facing |= facing or {}
    seen = view.observe(state, vram)
    assert len(seen) == ahead_feature_count(GAME)
    ways = dict(zip(("up", "down", "left", "right"), seen[OLD:-2].reshape(4, -1), strict=True))
    return ways, seen[-2:]


def test_with_no_ghost_about_every_run_lives():
    ways, _ = _look(RING, _state(pacman=(4, 0)))
    assert ways["left"].tolist() == ways["right"].tolist() == [1, 1, 1, 0]
    assert not ways["up"].any() and not ways["down"].any()


def test_a_ghost_coming_round_catches_the_run_that_goes_to_meet_it():
    # Blinky is on the far side of the ring, coming to the left of Pac-Man.
    state = _state(pacman=(4, 0), blinky=(4, 4)) | {"mode_timer": 1000}
    ways, _ = _look(RING, state, {"blinky": 3})
    assert ways["left"][:2].tolist() == [0, 0]
    assert ways["left"][2] == pytest.approx(5 / AHEAD, abs=1.5 / AHEAD)
    assert ways["right"].tolist() == [1, 1, 1, 0]


def test_ghosts_turn_round_when_the_clock_says_so():
    state = _state(pacman=(4, 0), blinky=(4, 4)) | {"mode_timer": 415}
    ways, clock = _look(RING, state, {"blinky": 3})
    # Told to turn back at 420, it now meets the run that went the other way.
    assert ways["left"][1] == 1 and ways["right"][1] == 0
    assert clock.tolist() == pytest.approx([1, 5 / 600])
    _, later = _look(RING, state | {"mode_timer": 421}, {"blinky": 3})
    assert later.tolist() == [0, 1]


def test_a_frightened_ghost_is_no_danger_until_its_time_is_up():
    state = _state(pacman=(4, 0), blinky=(6, 0)) | {"blinky_frightened": 1, "mode_timer": 1000}
    calm, _ = _look(RING, state | {"energizer_timer": 700}, {"blinky": 4})
    assert calm["left"][1] == 1
    over, _ = _look(RING, state | {"energizer_timer": 2}, {"blinky": 4})
    assert over["left"][1] == 0


def test_an_energizer_on_the_way_makes_the_ghosts_harmless():
    rows = ["     o  ", *RING[1:]]
    state = _state(pacman=(4, 0), blinky=(7, 2)) | {"mode_timer": 1000}
    assert _look(RING, state, {"blinky": 1})[0]["left"][1] == 0
    assert _look(rows, state, {"blinky": 1})[0]["left"][1] == 1
    # On level 5 that lasts 2 seconds, not 6, and on level 17 no time at all.
    assert _look(rows, state | {"level": 4}, {"blinky": 1})[0]["left"][:2].tolist() == [1, 0]
    assert _look(rows, state | {"level": 16}, {"blinky": 1})[0]["left"][0] == 0


def test_a_run_can_live_half_way_and_no_further():
    # Blinky is 20 tiles on, the long way round, and stops being frightened before Pac-Man is there.
    state = _state(pacman=(4, 0), blinky=(6, 0)) | {"blinky_frightened": 1, "mode_timer": 1000}
    ways, _ = _look(RING, state | {"energizer_timer": 200}, {"blinky": 4})
    assert ways["left"][:2].tolist() == [1, 0]


def test_blinky_hurries_when_few_dots_are_left_and_sooner_on_level_2():
    # He is right behind Pac-Man, going the same way.
    state = _state(pacman=(4, 0), blinky=(5, 0)) | {"mode_timer": 1000}

    def caught(**more):
        return _look(RING, state | more, {"blinky": 4})[0]["right"][1] == 0

    assert not caught(dots_remaining=11) and caught(dots_remaining=10)
    assert not caught(dots_remaining=15) and caught(dots_remaining=15, level=1)


def test_the_level_tables_are_the_games_own():
    levels = [_from_level(SPEEDS, level) for level in range(22)]
    counts = [(20, 10), (30, 15), *[(40, 20)] * 3, *[(50, 25)] * 3, *[(60, 30)] * 3]
    counts += [*[(80, 40)] * 3, *[(100, 50)] * 4, *[(120, 60)] * 4]
    assert [speeds[5:] for speeds in levels] == counts
    assert [speeds[0] for speeds in levels] == [80, 90, 90, 90, *[100] * 16, 90, 90]
    assert FRIGHTENED == (6, 5, 4, 3, 2, 5, 2, 2, 1, 5, 2, 1, 1, 3, 1, 1, 0, 1, 0)


def test_runs_end_at_a_wall():
    ways, _ = _look(["        "], _state(pacman=(5, 0)))
    assert ways["left"].tolist() == [0, 0, np.float32(2 / AHEAD), 0]
    assert ways["right"].tolist() == [0, 0, np.float32(5 / AHEAD), 0]


def test_dots_count_once_and_more_when_they_come_sooner():
    rows = ["  .     ", *RING[1:]]
    ways, _ = _look(rows, _state(pacman=(4, 0)))
    # Two tiles to the right, or twenty the other way round.
    assert ways["right"][3] == pytest.approx((1 - 1 / 48) / AHEAD)
    assert ways["left"][3] == pytest.approx((1 - 19 / 48) / AHEAD)


@pytest.mark.parametrize("stopped", [{"level_substate": 2}, {"death_flag": 1}])
def test_nothing_is_said_while_play_is_stopped(stopped):
    ways, clock = _look(RING, _state(pacman=(4, 0)) | stopped)
    assert not clock.any() and not any(values.any() for values in ways.values())


def test_the_maze_view_comes_first_and_is_unchanged():
    from killscreen.features import MazeView

    vram, state = _vram(RING), _state(pacman=(4, 0), blinky=(4, 4))
    seen = AheadView(GAME, vram).observe(state, vram)
    assert np.array_equal(seen[:OLD], MazeView(GAME, vram).observe(state, vram))


def test_the_values_are_the_same_to_the_last_bit():
    """48 short games in a made-up maze with junctions, a tunnel, a house and tiles where ghosts
    may not turn up. The values are those of the plain loop over ghosts that came first (commit
    732a666). Trained nets depend on them, so a change here means training again."""
    saved = np.load(Path(__file__).parent / "fixtures" / "pacman_ahead.npz")
    keys, vram = saved["keys"].tolist(), saved["vram"]
    view = AheadView(GAME, vram[0].tobytes())
    for row, state in enumerate(saved["states"].tolist()):
        if saved["first"][row]:
            view.forget()
        seen = view.observe(dict(zip(keys, state, strict=True)), vram[row].tobytes())
        assert seen.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_a_new_maze_starts_with_nothing_worked_out_for_the_old_one():
    # Two rings with a way across, in another place each: as many tiles, numbered alike up to it.
    mazes = [_vram([RING[0], *[line] * 3, RING[4]]) for line in (" ##.### ", " ####.# ")]
    view = AheadView(GAME, mazes[0])
    for pacman in ((1, 0), (1, 4), (0, 2)):
        for blinky in ((3, 0), (3, 4), (5, 0), (5, 4), (7, 2)):
            state = _state(pacman=pacman, blinky=blinky) | {"mode_timer": 1000}
            for vram in mazes:
                view.forget()
                alone = AheadView(GAME, vram).observe(state, vram)
                assert view.observe(state, vram).tobytes() == alone.tobytes()


def _goal(who, way, scatter=False, tile=(0, 0), blinky=(0, 0)):
    view = AheadView(GAME, _vram([" " * 28] * 31))
    number = view.number
    pacman = number[14, 20]
    tiles = np.array([[number[blinky], 0, 0, number[tile]]])
    goal = view._goals(scatter, view.aims[[pacman * 4 + way]], pacman, tiles)[0, who]
    return (np.array(divmod(goal, WIDE)) - divmod(LEAST, WIDE)).tolist()


def test_each_ghost_makes_for_its_own_tile():
    assert _goal(0, UP) == [14, 20]
    assert _goal(1, DOWN) == [14, 24] and _goal(1, UP) == [18, 16]
    assert _goal(2, RIGHT, blinky=(14, 18)) == [10, 22]
    assert _goal(3, UP, tile=(14, 10)) == [14, 20]
    assert _goal(3, UP, tile=(14, 13)) == CORNERS[3].tolist()
    assert [_goal(who, UP, scatter=True) for who in range(4)] == CORNERS.tolist()


def test_a_ghost_takes_the_shortest_way_but_never_back():
    view = AheadView(GAME, _vram([" " * 28] * 31))

    def leave(at, way, goal):
        entered = np.array([view.number[at] * 4 + way])
        return view._leave(entered, np.array([goal]) @ (WIDE, 1) + LEAST)[0]

    assert leave((10, 5), LEFT, (20, 5)) == LEFT
    # The goal is behind it: up comes before down.
    assert leave((10, 5), LEFT, (0, 5)) == UP
    # Ghosts may not turn up here.
    assert leave((12, 11), LEFT, (12, 0)) == LEFT


def test_the_clock_follows_the_level():
    assert phase_ends(0).tolist() == [420, 1620, 2040, 3240, 3540, 4740, 5040]
    assert phase_ends(3)[5] == 3540 + 1033 * 60
    assert phase_ends(9)[0] == 300


def test_other_games_have_no_such_view():
    with pytest.raises(ValueError, match="mode_timer"):
        KillscreenEnv("mspacman", obs_mode="maze_ahead")


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_ghosts_of_a_real_game_go_where_the_rules_say():
    """Across the first change from scatter to chase, with Pac-Man's own moves given.

    Every 4 frames for 192, each ghost that is out is on its tile or the next one.
    """
    env = KillscreenEnv(
        "pacman", obs_mode="maze_ahead", sticky_action_prob=0.0, start_delay_max_frames=0
    )
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        rng = np.random.default_rng(1)
        while env.last_state["mode_timer"] < 380:
            env.step(int(rng.integers(5)) if env._steps % 6 == 0 else env._last_action)
        view, state = env._maze_view, env.last_state
        ends = phase_ends(0)
        start = view._tile((0, 0))
        out, ghosts = view._ghosts(state, True, start, 0)
        look = Look(out, True, ends, _from_level(SPEEDS, 0))
        assert out[0] and state["lives"] == 3 and state["energizer_timer"] == 0
        for _ in range(48):
            before = env.last_state["mode_timer"]
            env.step(env._last_action)
            state = env.last_state
            at = view._tile((state["pacman_x"] // 8 - 2, state["pacman_y"] // 8 - 1))
            way = {1: UP, 2: DOWN, 3: LEFT, 4: RIGHT}.get(view.facing["pacman"], UP)
            aims, clock = view.aims[[at * 4 + way]], np.array([float(before)])
            view._move(look, ghosts, np.array([4.0]), np.array([at]), aims, clock, None)
            assert state["lives"] == 3 and state["energizer_timer"] == 0
            for who, ghost in enumerate(GAME.ghosts):
                if out[who]:
                    at = (state[f"{ghost.name}_x"] // 8 - 2, state[f"{ghost.name}_y"] // 8 - 1)
                    assert np.abs(view.where[ghosts["tile"][0, who]] - at).sum() <= 1, ghost.name
        assert before > 420
    finally:
        env.close()
