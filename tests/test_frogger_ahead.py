import os
from pathlib import Path

import numpy as np
import pytest
from frogger_board import board, rate

from killscreen.env import KillscreenEnv, view_timing
from killscreen.frogger_ahead import (
    AHEAD,
    CLOSE,
    MOVES,
    STICKY,
    Ahead,
    FroggerAheadView,
    frogger_view_size,
)
from killscreen.frogger_planner import Table
from killscreen.frogger_route import LANE_AT, LANES, speed
from killscreen.frogger_view import FROG, HOPPING, WAITING, FroggerView, frogger_feature_count

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)
RIVER = {
    "log_top": [80, 170, 250],
    "pairs": [20, 70, 120, 170, 220],
    "log_long": [110, 240],
    "log_short": [60, 140, 220],
    "threes": [40, 104, 168, 232],
}
CARS = {"car": [150, 40], "sedan": [90, 200], "racer": [30], "truck": [120]}
SPEEDS = {}
for row, pixels in ((3, 1), (4, 1), (5, 2), (6, 1), (7, 1), (9, 1), (10, 2), (11, 1), (13, 1)):
    SPEEDS |= rate(row, pixels)


def full(frog=(128, 9), **fields):
    return board(frog, lanes=RIVER | CARS, **SPEEDS | fields)


def table(state, held="noop"):
    row, x = state["frog_y"] >> 4, state["frog_x"]
    read = held not in MOVES or state[f"held_{held}"] > 0
    return Table(state, STICKY, AHEAD).options((0, row, x), held, read)


@pytest.mark.parametrize("frog", [(128, 14), (100, 11), (118, 9), (90, 7), (90, 5), (62, 3)])
@pytest.mark.parametrize("held", ["noop", "up", "left"])
@pytest.mark.parametrize("read", [0, 1])
def test_the_worth_of_each_move_is_the_planners_at_the_same_look(frog, held, read):
    fields = {f"held_{held}": read} if held != "noop" else {}
    state = full(frog, level=3, home_1_filled=1, **fields)
    found = Ahead().values(state, held)
    assert found == pytest.approx(table(state, held), abs=1e-3)


STRIP_SNAKE = {"snake_0_state": 1, "snake_0_right": 1, "snake_0_x": 60, "snake_0_y": 0x7E}
LOG_SNAKE = {"snake_1_state": 1, "snake_1_x": 80, "snake_1_y": 0x4E}
OTTER = {"otter_state": 1, "otter_x": 150, "otter_y": 0x60}


@pytest.mark.parametrize(
    ("frog", "creature"),
    [
        ((90, 8), STRIP_SNAKE),
        ((104, 8), STRIP_SNAKE),
        ((118, 9), STRIP_SNAKE),
        ((48, 5), LOG_SNAKE),
        ((90, 5), LOG_SNAKE),
        ((90, 6), LOG_SNAKE),
        ((174, 6), OTTER),
        ((188, 6), OTTER),
        ((174, 7), OTTER),
    ],
)
def test_snakes_and_the_otter_count_as_the_planner_counts_them(frog, creature):
    state = full(frog, level=3) | creature
    assert Ahead().values(state, "noop") == pytest.approx(table(state), abs=0.02)


def test_an_otter_makes_a_hop_towards_it_worth_less():
    state = full((188, 6), level=3)
    alone, seen = (Ahead().values(state | more, "noop") for more in ({}, OTTER))
    assert seen["left"] < alone["left"] - 0.3


def test_a_hop_into_a_bay_is_not_bitten():
    # As the first version had it: an otter around him gets a frog who stays, not one who gets home.
    state = board((120, 3), lanes={"log_top": [150]}, level=3, **rate(3, 0)) | OTTER
    found = Ahead().values(state | {"otter_x": 110, "otter_y": 0x30}, "noop")
    assert found["noop"] == 0 and found["up"] == pytest.approx(1 - STICKY, abs=1e-3)


def test_little_time_left_counts():
    state = full((128, 14), time_left=2)
    assert Ahead().values(state, "noop") == pytest.approx(table(state), abs=1e-3)


def test_a_hop_safe_to_land_that_leads_nowhere_is_worth_little():
    # The turtles above the strip are about to leave the board, with nothing behind them.
    state = board((44, 8), lanes={"threes": [70]}, **rate(7, 2))
    lands = FROG + WAITING + MOVES.index("up") * HOPPING + 1
    assert FroggerView().observe(state, "noop")[lands] == 1
    found = Ahead().values(state, "noop")
    assert found["up"] < 0.3 < 0.7 < found["noop"]


def later(state, frames):
    """The same board so many frames on, with a hop's worth of nothing done to the frog."""
    after = dict(state)
    for lane in LANES:
        pixels = int(speed(state, lane))
        for i in range(state[f"{lane.name}_count"]):
            after[f"{lane.name}_{i}_x"] = (state[f"{lane.name}_{i}_x"] + pixels * frames) % 256
    after["pairs_clock"] = (state["pairs_clock"] + frames) % 256
    after["threes_clock"] = (state["threes_clock"] + 2 * frames) % 256
    return after


def test_what_is_kept_between_states_changes_no_value():
    kept, state = Ahead(), full((128, 9))
    kept.values(state, "noop")
    board_then = kept.board
    for change in ({}, {"frog_y": 5 * 16}, {"time_left": 40}):
        state = later(state, 10) | change
        assert kept.values(state, "noop") == Ahead().values(state, "noop")
    assert kept.board is board_then
    # A lane that does not run as forecast.
    state = later(state, 5) | rate(6, 3)
    assert kept.values(state, "noop") == Ahead().values(state, "noop")
    assert kept.board is not board_then


def test_a_bay_filled_since_changes_what_is_kept():
    state = board((72, 3), lanes={"log_top": [100]}, **rate(3, 0))
    kept = Ahead()
    before = kept.values(state, "noop")
    state |= {"home_1_filled": 1}
    after = kept.values(state, "noop")
    assert after == Ahead().values(state, "noop") and after["up"] < before["up"]


@pytest.mark.parametrize(
    ("frog", "before", "since"),
    [
        ((28, 3), {}, {"river_crocodile": 1}),
        ((40, 7), {"threes_clock": 40}, {"threes_clock": 140}),
    ],
)
def test_a_crocodile_or_a_dive_the_lanes_do_not_show_changes_what_is_kept(frog, before, since):
    kept, state = Ahead(), full(frog, level=3, **before)
    kept.values(state, "noop")
    state = later(state, 10) | since
    assert kept.values(state, "noop") == Ahead().values(state, "noop")


def test_a_snake_is_placed_by_the_lanes_as_they_run_from_now():
    # Its log moves every third frame, so 10 frames on the log is at another point of that beat.
    kept, state = Ahead(), full((16, 6), level=3, **rate(5, 1, every=3)) | LOG_SNAKE
    kept.values(state, "noop")
    board_then = kept.board
    moved = {f"log_long_{i}_x": x + 3 * LANE_AT[5].way for i, x in enumerate(RIVER["log_long"])}
    state = later(state, 10) | moved | rate(5, 1, every=3, wait=2)
    assert kept.values(state, "noop") == Ahead().values(state, "noop")
    assert kept.board is board_then


def test_the_values_are_those_the_trained_nets_were_given():
    """40 short made-up games on levels 0 to 255 with snakes, the otter, crocodiles, dives and
    filled bays. The values are those of the first version (commit 0b0fe11). Trained nets depend
    on them, so a change here means training again."""
    saved = np.load(Path(__file__).parent / "fixtures" / "frogger_ahead.npz")
    keys = saved["keys"].tolist()
    for row, (state, held) in enumerate(zip(saved["states"].tolist(), saved["held"], strict=True)):
        if saved["first"][row]:
            view = FroggerAheadView()
        seen = view.observe(dict(zip(keys, state, strict=True)), str(held))
        assert seen.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_the_view_ends_with_what_each_move_leads_to():
    seen = FroggerAheadView().observe(full(), "noop")
    old = frogger_feature_count()
    worth, off = seen[old : old + 5], seen[old + 5 :]
    assert seen.shape == (frogger_view_size("frogger_ahead"),) and seen.dtype == np.float32
    np.testing.assert_array_equal(seen[:old], FroggerView().observe(full(), "noop"))
    found = Ahead().values(full(), "noop")
    assert worth.tolist() == pytest.approx([found.get(m, 0) for m in ("noop", *MOVES)])
    assert off == pytest.approx(np.minimum((worth.max() - worth) / CLOSE, 1))
    assert off.min() == 0


def test_the_values_are_empty_without_a_frog_in_play_or_on_the_home_row():
    old = frogger_feature_count()
    assert not FroggerAheadView().observe(full(dying=1), "noop").any()
    assert not FroggerAheadView().observe(full((128, 2)), "noop")[old:].any()


@needs_roms
def test_the_env_plays_from_the_view_and_kept_work_changes_nothing():
    env = KillscreenEnv("frogger", obs_mode="frogger_ahead", **view_timing("frogger_ahead"))
    names, rng = env.game.action_names(), np.random.default_rng(1)
    try:
        seen, _ = env.reset(seed=1)
        for _ in range(60):
            assert env.observation_space.contains(seen)
            action = int(rng.integers(len(names)))
            seen, *_ = env.step(action)
            held = names[env._last_action]
            np.testing.assert_array_equal(seen, FroggerAheadView().observe(env.last_state, held))
    finally:
        env.close()
