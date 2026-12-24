import numpy as np
import pytest
from test_dkong_rivet_route import _state

from killscreen.dkong_rivet_forecast import (
    DOWN,
    HORIZON,
    LEFT,
    LEFT_SLOW,
    PLANS,
    RIGHT,
    TIMES,
    UP,
    Fireball,
    fireball_paths,
    forecast,
    mario_paths,
    pace,
)
from killscreen.dkong_rivet_route import RIVET_BIT

ALL = 255


def _at(frame):
    return list(TIMES).index(frame)


def test_a_fireball_walks_on_until_it_picks_a_way():
    paths = fireball_paths(Fireball(140, 160, RIGHT, 10, 0, 0), ALL, 2, 1.0)
    assert paths.odds.sum() == pytest.approx(1)
    assert paths.x[:, _at(20)] == pytest.approx(150)
    # Then half the time it turns back, slowly.
    back = paths.x[:, _at(60)] < 150
    assert paths.odds[back].sum() == pytest.approx(0.5)
    assert paths.x[back][:, _at(60)] == pytest.approx(150 - 40 * 0.375)
    assert (paths.y == 160).all()


def test_a_fireball_picks_a_way_again_86_frames_later():
    paths = fireball_paths(Fireball(140, 160, LEFT_SLOW, 1, 0, 0), ALL, 2, 1.0)
    # It picks at frame 2 and at frame 88, each time slowly left or right.
    assert sorted(paths.x[:, _at(88)]) == pytest.approx([107, 107, 182.25, 182.25])
    assert sorted(paths.x[:, -1]) == pytest.approx([104, 111, 179.25, 186.25])
    assert paths.odds.tolist() == [0.25] * 4


def test_a_fireball_turns_back_at_a_gap_and_at_the_end_of_the_floor():
    gap = ALL & ~(1 << RIVET_BIT[2, 179])
    before_gap = fireball_paths(Fireball(165, 160, RIGHT, 43, 0, 0), gap, 2, 1.0)
    assert before_gap.x.max() == pytest.approx(175, abs=1)
    assert before_gap.x[:, _at(40)] == pytest.approx(175 - 10, abs=1)
    end = fireball_paths(Fireball(40, 160, LEFT_SLOW, 43, 0, 0), ALL, 2, 1.0)
    assert end.x.min() == pytest.approx(32, abs=1)


@pytest.mark.parametrize(
    ("way", "x", "mario_floor", "took"),
    [
        (RIGHT, 115, 2, {120: 0.25}),  # up at x 123
        (LEFT, 130, 2, {120: 0.25}),
        (LEFT_SLOW, 130, 2, {}),
        (RIGHT, 85, 1, {200: 0.25}),  # down at x 91, as Mario is below
        (RIGHT, 85, 2, {}),
        (RIGHT, 85, 3, {}),
    ],
)
def test_a_fireball_takes_one_ladder_in_four(way, x, mario_floor, took):
    paths = fireball_paths(Fireball(x, 160, way, 43, 0, 0), ALL, mario_floor, 1.0)
    assert paths.odds.sum() == pytest.approx(1)
    climbed = np.abs(paths.y[:, _at(60)] - 160) > 1
    assert paths.odds[climbed].sum() == pytest.approx(sum(took.values()))
    for floor in took:
        assert (np.sign(paths.y[climbed][:, -1] - 160) == np.sign(floor - 160)).all()


def test_a_fireball_on_a_ladder_goes_on_to_its_end():
    down = fireball_paths(Fireball(91, 180, DOWN, 20, 208, 0), ALL, 1, 1.0)
    assert down.y[:, _at(20)] == pytest.approx(190)
    assert down.y[:, -1] == pytest.approx(200)
    assert down.x[:, -1].max() < 91
    up = fireball_paths(Fireball(91, 180, UP, 20, 168, 0), ALL, 1, 1.0)
    assert up.y[:, _at(60)] == pytest.approx(170)


def _paths(state):
    x, y = mario_paths(state)
    return {plan: (x[i], y[i]) for i, plan in enumerate(PLANS)}


def test_the_plans_of_a_mario_on_a_floor():
    paths = _paths(_state(100, 160))
    assert (paths["stand"][0] == 100).all()
    assert paths["step_right"][0][-1] == 124 and paths["walk_right"][0][-1] == 164
    assert paths["jump_left"][0][-1] == pytest.approx(79.5)
    assert paths["jump_left"][1].min() == 146 and paths["jump_left"][1][-1] == 160
    # Up from x 123, down at x 91.
    assert paths["up"][0][-1] == 123 and paths["up"][1][-1] < 140
    assert paths["down"][0][-1] == 91 and paths["down"][1][-1] == 200


def test_mario_does_not_walk_into_gaps_or_off_the_floor():
    gap = [i for i in range(8) if i != RIVET_BIT[2, 75]]
    assert _paths(_state(90, 160, gap))["walk_left"][0].min() == 76
    assert _paths(_state(40, 160, gap))["walk_left"][0].min() == 28
    # No ladder down on the piece of floor between x 28 and the gap but the one at x 35.
    assert _paths(_state(60, 160, gap))["down"][0][-1] == 35
    assert _paths(_state(90, 80))["walk_right"][0].max() == 100


def test_in_the_air_every_plan_begins_with_the_rest_of_the_jump():
    air = {"mario_jumping": 1, "mario_jump_frames": 21, "mario_jump_dx": 0xFF80}
    paths = _paths(_state(100, 146, **air))
    assert paths["stand"][0][-1] == paths["walk_left"][0][_at(20)] == pytest.approx(90)
    assert paths["stand"][1][[0, -1]].tolist() == [147, 160]
    assert paths["walk_left"][0][-1] < 90 < paths["walk_right"][0][-1]
    # He lands at frame 20 and stands for 4 more.
    assert paths["walk_left"][0][_at(24)] == 90 > paths["walk_left"][0][_at(26)]


def test_on_a_ladder_only_the_climbs_move():
    paths = _paths(_state(91, 180, mario_on_ladder=1))
    assert (paths["walk_left"][0] == 91).all() and (paths["jump"][1] == 180).all()
    assert paths["up"][1][-1] == 160 and paths["down"][1][-1] == 200


def test_the_forecast_tells_a_safe_jump_from_a_landing_on_a_fireball():
    state = _state(150, 160)
    coming = forecast(state, [Fireball(174, 160, LEFT, 43, 0, 0)], 1.0)
    odds = dict(zip(PLANS, coming.soon, strict=True))
    assert odds["jump_right"] == 0 and odds["stand"] == 1
    # It may turn in time to be where he comes down.
    turning = forecast(state, [Fireball(174, 160, LEFT, 4, 0, 0)], 1.0)
    assert turning.soon[PLANS.index("jump_right")] == pytest.approx(0.5)
    assert coming.standing[0][0] == 1 and coming.standing[0][1] == pytest.approx(32, abs=2)


def test_the_odds_of_several_fireballs_add_up():
    fire = Fireball(174, 160, LEFT, 4, 0, 0)
    state, jump = _state(150, 160), PLANS.index("jump_right")
    assert forecast(state, [fire, fire], 1.0).soon[jump] == pytest.approx(0.75)
    none = forecast(state, [], 1.0)
    assert not none.late.any() and (none.first == HORIZON).all()


@pytest.mark.parametrize(
    ("difficulty", "a_frame"), [(1, 0.5), (2, 0.625), (3, 0.75), (4, 0.75), (5, 0.875)]
)
def test_fireballs_get_faster_with_the_difficulty(difficulty, a_frame):
    paths = fireball_paths(Fireball(140, 160, RIGHT, 43, 0, 0), ALL, 0, pace(difficulty))
    on_the_floor = (paths.y == 160).all(axis=1)
    assert paths.x[on_the_floor][:, _at(20)] == pytest.approx(140 + 20 * a_frame)


def test_a_fast_fireball_picks_a_way_sooner():
    paths = fireball_paths(Fireball(140, 160, RIGHT, 30, 0, 0), ALL, 2, pace(3))
    # 30 moves at 3 every 4 frames.
    turned = paths.x[:, _at(48)] < paths.x[:, _at(40)]
    assert paths.odds[turned].sum() == pytest.approx(0.5)
    assert paths.x[:, _at(40)] == pytest.approx(170)


def test_a_fireball_standing_at_a_ladder_top_waits_there():
    paths = fireball_paths(Fireball(123, 120, LEFT_SLOW, 40, 0, 30), ALL, 2, pace(3))
    assert paths.x[:, _at(40)] == pytest.approx(123)
    assert (paths.x[:, _at(60)] < 118).all()
    still = fireball_paths(Fireball(123, 120, LEFT_SLOW, 40, 0, 255), ALL, 2, pace(3))
    assert still.odds.tolist() == [1.0]
    assert (still.x == 123).all()
