import os

import numpy as np
import pytest
from frogger_board import board, rate

from killscreen.env import KillscreenEnv
from killscreen.frogger_route import (
    GONE,
    HOPS,
    LANE_AT,
    LANES,
    Forecast,
    Frogs,
    bay_at,
    bay_open,
    bays_open,
    cause_of_death,
    objects,
    shifts,
    speed,
    under,
)

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)
LOGS = {"log_top": [150], "log_long": [150], "log_short": [150]}


def hop(state, move, frames=10, start=0):
    frogs = Frogs(
        Forecast(state, start + frames + 1),
        start,
        np.array([state["frog_x"]]),
        np.array([state["frog_y"]]),
        np.array([HOPS.get(move, (0, 0))]),
    )
    for frame in range(1, frames + 1):
        frogs.step(frame <= 6)
    return int(frogs.x[0]), int(frogs.y[0]), bool(frogs.dead[0]), int(frogs.bay[0])


def test_lanes_move_by_whole_pixels():
    truck, tractor = LANE_AT[9], LANE_AT[12]
    assert shifts(board(**rate(9, 2)), truck, 3).tolist() == [0, -2, -4, -6]
    assert shifts(board(**rate(12, 1, every=3)), tractor, 7).tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    # A count that runs on ends first, and pays one pixel at any speed.
    waiting = board(**rate(12, 1, every=3, wait=2))
    assert shifts(waiting, tractor, 6).tolist() == [0, 0, 1, 1, 1, 2, 2]
    assert shifts(board(**rate(12, 2, wait=2)), tractor, 4).tolist() == [0, 0, 1, 3, 5]
    assert speed(waiting, tractor) == pytest.approx(1 / 3)
    assert speed(board(**rate(9, 2)), truck) == -2


def test_a_hop_is_16_pixels_in_8_of_10_frames():
    assert hop(board(), "up", 1)[:2] == (128, 224)
    assert hop(board(), "up", 2)[:2] == (128, 222)
    assert hop(board(), "up") == (128, 208, False, -1)
    assert hop(board(), "left") == (112, 224, False, -1)
    assert hop(board(), None) == (128, 224, False, -1)


def test_a_car_hits_a_frog_in_its_reach():
    # Dead at rest with the car's x from frog x + 3 to + 11 + width; the second check, 9 pixels
    # further on, is part of it.
    for x, dead in ((130, False), (131, True), (128 + 29, True), (128 + 30, False)):
        assert hop(board((128, 10), {"racer": [x]}), None, 2)[2] == dead


def test_the_river_carries_a_frog_on_a_log_and_drowns_the_rest():
    state = board((128, 6), LOGS, **rate(6, 1))
    assert hop(state, None) == (138, 96, False, -1)
    assert hop(state | {"log_short_0_x": 128 + 11}, None, 1)[2]
    assert not hop(state | {"log_short_0_x": 128 + 12}, None, 1)[2]
    assert not hop(state | {"log_short_0_x": 128 + 55}, None, 1)[2]
    assert hop(state | {"log_short_0_x": 128 + 56}, None, 1)[2]
    edge = board((225, 6), {"log_short": [245]}, **rate(6, 1))
    assert not hop(edge, None, 5)[2] and hop(edge, None, 6)[2]


def test_the_last_turtles_dive():
    state = board((128, 7), {"threes": [30, 145]}, threes_clock=70)
    threes = LANE_AT[7]
    assert [under(state, threes, frames) for frames in (4, 5, 12, 13)] == [False, True, True, False]
    assert not hop(state, None, 4)[2] and hop(state, None, 5)[2]
    assert not hop(state | {"threes_0_x": 145, "threes_1_x": 30}, None, 9)[2]


def test_bays():
    assert [bay_at(x) for x in (20, 21, 28, 29, 69, 213, 220, 221)] == [
        *(None, 0, 0, None, 1, 4, 4, None)
    ]
    top = {"log_top": [150]}
    assert hop(board((120, 3), top), "up")[2:] == (False, 2)
    assert hop(board((110, 3), top), "up")[2:] == (True, -1)
    # Under a filled bay the stick does nothing.
    assert hop(board((120, 3), top, home_2_filled=1), "up") == (120, 48, False, -1)
    assert hop(board((120, 3), top, home_2_filled=1), "left") == (120, 48, False, -1)


def test_a_frog_is_in_the_bay_in_the_sixth_frame_of_his_hop():
    state = board((120, 3), {"log_top": [150]})
    frogs = Frogs(Forecast(state, 11), 0, np.array([120]), np.array([48]), np.array([[0, -1]]))
    for frame in range(1, 11):
        frogs.step(frame <= 6)
    assert (frogs.bay[0], frogs.when[0]) == (2, 6)


def test_the_bay_crocodile_bites_from_80_to_176():
    def chance(clock, frame=0, **fields):
        state = board(level=2, bay_crocodile=3, bay_clock=clock, **fields)
        return [Forecast(state, 1).bay_open(frame, bay) for bay in (2, 1)]

    assert chance(79) == [1, 1] and chance(80) == [0, 1]
    assert chance(175) == [0, 1] and chance(176) == [1, 1]
    # Where the next one comes is not known.
    assert chance(200, 56 + 80) == [pytest.approx(5 / 6)] * 2
    assert chance(100, home_1_filled=1) == [0, 0]
    odd = board(level=3, bay_visitor=3, bay_clock=100)
    assert Forecast(odd, 1).bay_open(0, 2) == 1


@pytest.mark.parametrize("level", [2, 3])
@pytest.mark.parametrize("clock", [1, 100, 200])
def test_the_chances_for_all_bays_are_those_for_each(level, clock):
    state = board(level=level, bay_crocodile=3, bay_clock=clock, home_1_filled=1)
    alone = [[bay_open(state, frame, bay) for frame in range(500)] for bay in range(5)]
    assert bays_open(state, 500).tolist() == alone


def test_the_first_top_log_can_have_a_mouth():
    log = {"log_top": [150]}
    for x, dead in ((110, False), (111, True), (138, True)):
        state = board((x, 3), log, level=2, river_crocodile=1)
        assert hop(state, None, 1)[2] == dead
        assert not hop(state | {"river_crocodile": 0}, None, 1)[2]
        assert not hop(state | {"level": 1}, None, 1)[2]
    # It changes places with a log each time it comes round, until level 5.
    passing = board(lanes={"log_top": [250]}, level=2, river_crocodile=1, **rate(3, 1))
    mouths = Forecast(passing, 80).mouth.any(axis=1)
    assert mouths[1] and not mouths[60]
    assert Forecast(passing | {"level": 5}, 80).mouth.any(axis=1)[60]


def test_snakes_bite_in_front():
    right = board(level=3, snake_0_state=1, snake_0_right=1, snake_0_x=100, snake_0_y=0x7E)
    bitten = Forecast(right, 41).bitten[:, 8]
    assert np.flatnonzero(bitten[4]).tolist() == list(range(102, 121))
    assert np.flatnonzero(bitten[40]).tolist() == list(range(120, 139))
    slower = Forecast(right | {"level": 6}, 41).bitten[:, 8]
    assert np.flatnonzero(slower[40]).tolist() == list(range(110, 129))
    left = Forecast(right | {"snake_0_right": 0}, 4).bitten[4, 8]
    assert np.flatnonzero(left).tolist() == list(range(81, 100))
    for x, dead in ((110, True), (130, False)):
        assert hop(right | {"frog_x": x, "frog_y": 0x80}, None, 1)[2] == dead


def test_a_snake_turns_at_the_end_of_its_log():
    state = board(lanes={"log_long": [120]}, level=3, snake_0_state=1, snake_0_right=1)
    state |= {"snake_0_x": 100, "snake_0_y": 0x4E}
    places, right = Forecast(state, 60).creatures["snake_0"]
    assert (places[0], places[20], right[19]) == (100, 105, True)
    assert (places[24], places[28], right[24]) == (105, 104, False)


def test_an_otter_swims_to_the_end_of_its_gap():
    state = board(lanes={"log_short": [50, 200]}, level=3, otter_state=1, otter_y=0x60)
    # Its gap ends 44 + 19 pixels short of the next log's x.
    board_ = Forecast(state | {"otter_x": 130}, 100)
    places, _ = board_.creatures["otter"]
    assert (places[8], places[56], places[80]) == (131, 137, GONE)
    assert np.flatnonzero(board_.bitten[8, 6]).tolist() == list(range(136, 154))
    left = Forecast(state | {"otter_x": 60, "otter_left": 1}, 100)
    assert left.creatures["otter"][0][8] == 59
    assert np.flatnonzero(left.bitten[8, 6]).tolist() == list(range(38, 56))


def test_a_creature_that_is_not_where_it_should_be_is_noticed():
    state = board(level=3, snake_0_state=1, snake_0_right=1, snake_0_x=100, snake_0_y=0x7E)
    forecast = Forecast(state, 40)
    assert forecast.creatures_match(state | {"snake_0_x": 120}, 40)
    assert not forecast.creatures_match(state | {"snake_0_x": 110}, 40)
    assert not forecast.creatures_match(state | {"snake_0_x": 120, "snake_0_right": 0}, 40)
    assert not forecast.creatures_match(state | {"snake_0_state": 0}, 40)
    assert not forecast.creatures_match(state | {"snake_0_x": 120, "otter_state": 1}, 40)


@pytest.mark.parametrize(
    ("frog", "fields", "cause"),
    [
        ((128, 10), {}, "traffic"),
        ((128, 6), {"drowned": 1}, "water"),
        ((128, 6), {"time_left": 0}, "time"),
        ((232, 6), {}, "carried off"),
        ((120, 2), {}, "bank"),
        ((120, 2), {"bay_crocodile": 3}, "bay crocodile"),
        ((120, 8), {"snake_0_state": 1, "snake_0_x": 125, "snake_0_y": 0x7E}, "snake"),
        ((120, 6), {"otter_state": 1, "otter_x": 110, "otter_y": 0x60}, "otter"),
        ((120, 3), {"river_crocodile": 1, "log_top_0_x": 130}, "river crocodile"),
    ],
)
def test_cause_of_death(frog, fields, cause):
    state = board(frog, level=4, dying=1) | fields
    if cause in ("bank", "bay crocodile"):
        state["frog_y"] = 0x28
    assert cause_of_death(state) == cause


@needs_roms
def test_the_forecast_holds_in_play():
    env = KillscreenEnv(
        "frogger", obs_mode="frogger", frame_skip=5, sticky_action_prob=0, start_delay_max_frames=0
    )
    try:
        env.reset(seed=0)
        first = env.last_state
        forecast = Forecast(first, 400)
        names = env.game.action_names()
        route = "up right up up left up up up left left up up up up up".split()
        frogs = None
        for step in range(80):
            move = route[step // 2] if step % 2 == 0 and step // 2 < len(route) else "noop"
            before = env.last_state
            if move != "noop":
                frogs = Frogs(
                    forecast,
                    5 * step,
                    np.array([before["frog_x"]]),
                    np.array([before["frog_y"]]),
                    np.array([HOPS[move]]),
                )
            env.step(names.index(move))
            state = env.last_state
            for lane in LANES:
                assert objects(state, lane) == forecast.objects(lane, 5 * step + 5)
                if f"{lane.name}_under" in state:
                    assert under(first, lane, 5 * step + 5) == state[f"{lane.name}_under"]
            if step < 2 * len(route):
                for frame in range(5):
                    frogs.step(step % 2 == 0 or frame == 0)
                assert (frogs.x[0], frogs.y[0]) == (state["frog_x"], state["frog_y"])
                assert not state["dying"] and not frogs.dead[0]
    finally:
        env.close()
