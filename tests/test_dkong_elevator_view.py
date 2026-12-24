import os

import numpy as np
import pytest
from test_dkong_elevator_route import _ride, _state

from killscreen.dkong_elevator_crossing import Crossing
from killscreen.dkong_elevator_route import DOWN_X, LADDERS, LEDGES, UP_X
from killscreen.dkong_elevator_view import (
    PARTS,
    ElevatorView,
    elevator_feature_count,
    elevator_feature_counts,
)
from killscreen.dkong_rivet_route import MOVES
from killscreen.env import KillscreenEnv


def _parts(values):
    """The view split into its named parts."""
    ends = np.cumsum([width for _, width in PARTS])
    return dict(zip((name for name, _ in PARTS), np.split(values, ends[:-1]), strict=True))


def _see(*states, last="noop"):
    view = ElevatorView()
    for state in states:
        seen = view.observe(state, last)
    return _parts(seen)


def _near(values):
    return pytest.approx(values, abs=1e-6)


def test_each_part_is_as_wide_as_it_says():
    # The kept elevator net reads the first 208.
    assert elevator_feature_counts() == [52, 62, 96, 146, 174, 190, 208, 223]
    springs = [(3, 80, 0), (60, 70, 5), (120, 62, 8), (180, 70, 4), (203, 150, 0)]
    for state in (
        _state(100, 128, fires=[(80, 128), (227, 120)], springs=springs),
        _state(203, 150, mario_on_ladder=1),
        _state(110, 110, mario_jumping=1),
        _ride(122, 130),
    ):
        view = ElevatorView()
        assert view.observe(state, "noop").shape == (223,)
        for name, width in PARTS:
            assert len(getattr(view, f"_{name}")()) == width


def test_the_view_shows_where_mario_is_and_his_last_move():
    before = _state(97, 128)
    mario = _see(before, _state(100, 128, bonus_left=8), last="right")["mario"]
    assert mario[:20].tolist() == [float(name == "C1") for name in LEDGES]
    assert mario[20:33].tolist() == [0] * 13
    assert mario[33:41].tolist() == _near([100 / 255, 128 / 255, 0, 0, 0, 0, 0.5, 0])
    assert mario[41:49].tolist() == [float(move == "right") for move in MOVES]
    assert mario[49:].tolist() == _near([0.1, 1, 1 / 60])
    ladder = _see(_state(203, 152, mario_on_ladder=1))
    assert ladder["mario"][20:31].tolist() == [float(at[0] == 203) for at in LADDERS] + [1]
    assert ladder["room"].tolist() == _near([0] * 8 + [16 / 72, 16 / 72])


def test_the_view_shows_the_room_to_each_side():
    assert _see(_state(100, 128))["room"].tolist() == _near(
        [0, 32 / 80, 1, 1, 0, 7 / 80, 7 / 32, 7 / 8, 0, 0]
    )
    assert _see(_state(23, 224))["room"][0] == 1
    assert _see(_ride(125, 160))["room"][5:8].tolist() == _near([5 / 80, 5 / 32, 5 / 8])


def test_the_view_shows_the_lifts_around_mario_and_when_to_jump_off():
    lifts = [(UP_X, 90), (UP_X, 120), (UP_X, 172), (UP_X, 240), (DOWN_X, 132)]
    seen = _see(_state(60, 128, lifts=lifts))["lifts"]
    assert seen[:2].tolist() == _near([-5 / 120, -5 / 24])
    assert seen[2:6].tolist() == _near([1, -8 / 110, -8 / 32, -1])
    assert seen[6:10].tolist() == _near([1, -38 / 110, -1, -1])
    assert seen[10:14].tolist() == _near([1, 44 / 110, 1, 1])
    assert seen[16:24].tolist() == [0] * 8
    assert seen[24:28].tolist() == _near([1, 4 / 110, 4 / 32, 0.5])
    assert seen[28:].tolist() == [0] * 6
    # B1 can be reached from y 128 or higher at x 125, and B2 from 141 to 146.
    assert _see(_ride(125, 136))["lifts"][28:31].tolist() == _near([-0.5, 5 / 16, 10 / 16])


def test_the_view_shows_a_spring_where_it_drops_and_when_it_is_nearest():
    spring = _see(_state(153, 80, springs=[(53, 80, 0)], difficulty=3))["springs"]
    assert spring[:2].tolist() == _near([1 / 30, 0.6])
    # It drops at x 203 after 76 frames, and touches Mario after 50.
    assert spring[2:10].tolist() == _near([1, -100 / 150, -1, 0, 0, 0, 0.5, 1])
    assert spring[10] == _near(76 / 150)
    assert spring[13] == 0
    assert spring[14:].tolist() == [0] * 36


def test_the_view_leaves_out_a_spring_before_it_shows_at_the_edge():
    none = _state(27, 224)
    hidden, shown = (_state(27, 224, springs=[(x, 69, 4)]) for x in (11, 12))
    assert np.array_equal(_see(none, hidden)["springs"], _see(none, none)["springs"])
    wrapping = _state(27, 224, springs=[(250, 69, 4)])
    assert np.array_equal(_see(none, wrapping)["springs"], _see(none, none)["springs"])
    seen = _see(none, hidden, shown)["springs"]
    assert (seen[0], seen[2]) == (0, 1)


def test_the_view_counts_the_steps_since_a_spring_came():
    none, one = _state(27, 224), _state(27, 224, springs=[(13, 65, 5)])
    assert _see(none, one)["springs"][0] == 0
    assert _see(none, one, one, one)["springs"][0] == _near(2 / 30)


def test_the_view_shows_how_long_each_move_is_safe_from_springs():
    assert _see(_state(147, 80))["moves"].tolist() == [1] * 16
    moves = _see(_state(153, 80, springs=[(121, 62, 9)]))["moves"].reshape(8, 2)
    assert 0 < moves[MOVES.index("noop"), 0] < 0.5
    assert moves[MOVES.index("left"), 0] < moves[MOVES.index("right"), 0]


def test_the_view_shows_fireballs_and_their_heading_but_not_their_next_turn():
    before, now = (_state(80, 128, fires=[(x, 128)]) for x in (103, 101))
    fire = _see(before, now)["fireballs"]
    assert fire[3:12].tolist() == _near([21 / 120, 21 / 32, 1, 0, 0, -0.5, 0, 1, 1])
    assert fire[12:14].tolist() == [0, 1]
    assert fire[14:].tolist() == [0] * 14
    turned = now | {"fireball_0_way": 1}
    assert np.array_equal(_see(before, turned)["fireballs"], fire)


def test_the_view_holds_the_plain_ways_moves():
    fire = _state(82, 128, fires=[(100, 128)])
    route = _see(_state(82, 128, fires=[(103, 128)]), fire)["route"]
    assert route[2:10].tolist() == [float(move == "jump_right") for move in MOVES]
    assert route[10:].tolist() == [float(move == "right") for move in MOVES]


def test_the_view_shows_what_each_move_over_the_top_ledge_is_worth():
    top = _state(179, 112, springs=[(60, 74, 2), (180, 74, 2)], level=4)
    worths = list(Crossing().worths(top, "right").values())
    seen = _see(top, last="right")["crossing"]
    assert seen[:5].tolist() == _near(worths)
    off = [max(worths) - worth for worth in worths]
    assert seen[5:].tolist() == _near(
        [min(o / 0.1, 1) for o in off] + [min(o / 0.01, 1) for o in off]
    )
    assert not _see(top | {"level": 3})["crossing"].any()


def test_the_view_forgets_where_on_the_crossing_mario_was():
    rung = _state(179, 110, springs=[(60, 74, 2)], level=4, mario_on_ladder=1)
    view = ElevatorView()
    view.observe(rung, "up")
    view.observe(rung | {"mario_alive": 0}, "up")
    assert np.array_equal(view.observe(rung, "up"), ElevatorView().observe(rung, "up"))


@pytest.mark.parametrize("change", [{"screen": 4}, {"mario_alive": 0}, {"step": 0x0D}])
def test_the_view_is_empty_and_forgets_while_mario_is_not_in_play(change):
    view = ElevatorView()
    view.observe(_state(27, 224), "noop")
    assert not view.observe(_state(27, 224) | change, "noop").any()
    fresh = _parts(view.observe(_state(30, 224), "noop"))
    assert np.array_equal(fresh["mario"], _see(_state(30, 224))["mario"])


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_a_fourth_net_has_its_turn_on_the_elevators():
    four = KillscreenEnv("dkong", obs_mode="dkong_wide+dkong_levels+elevators+rivets")
    alone = KillscreenEnv("dkong", obs_mode="elevators")
    try:
        obs, _ = four.reset(seed=1)
        assert four.observation_space.contains(obs) and obs["turn"].tolist() == [1]
        assert alone.reset(seed=1)[0].shape == (elevator_feature_count(),)
        rivets = {"rivets_left": 1, "rivet_0_present": 1}
        for change, turn in (
            ({"screen": 1, "level": 1}, 1),
            ({"screen": 1}, 2),
            ({"screen": 2}, 1),
            ({}, 3),
            ({"mario_alive": 0}, 0),
            ({"screen": 4, "mario_y": 240} | rivets, 4),
        ):
            seen = four._see_dkong(_state(100, 128) | change)
            assert seen["turn"].tolist() == [turn]
            assert seen["elevators"].any() == (turn == 3)
    finally:
        four.close()
        alone.close()
