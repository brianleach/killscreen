import os
import random

import numpy as np
import pytest
from test_dkong_elevator_route import _state

from killscreen.dkong_elevator_crossing import (
    DEAD,
    FIRST_LADDER,
    FLOOR,
    FOOT_X,
    HELD,
    LAST_LADDER,
    ON_LEDGE,
    SPOTS,
    TOP,
    WAYS,
    Crossing,
    _on,
    crossing_table,
    spring_clock,
)
from killscreen.dkong_elevator_route import SPRING_TOP, TABLE_LOW, spring_path
from killscreen.dkong_start import ELEVATORS, start_at
from killscreen.env import KillscreenEnv

PATHS = [spring_path((248 + entry) % 256, SPRING_TOP, TABLE_LOW) for entry in range(16)]


def _spring(age, entry):
    """A spring as _state takes it. RAM holds x as a byte."""
    x, y = PATHS[entry][age - 1] if age else ((248 + entry) % 256, SPRING_TOP)
    return x, y, age % 25


def _springs(since, *entries):
    """Springs that came in `since` frames ago and every 60 before that."""
    return [_spring(since + 60 * back, entry) for back, entry in enumerate(entries)]


def _at(x, y, springs, **fields):
    return _state(x, y, springs=springs, **{"level": 4} | fields)


def _worths(state, last="noop"):
    return Crossing().worths(state, last)


def test_the_springs_tell_when_the_last_one_came_and_where():
    for since in range(10, 60):
        for entry in range(16):
            older = (entry * 7 + since) % 16
            seen = _state(179, 112, springs=_springs(since, entry, older))
            assert spring_clock(seen) == (since, [entry, older])
    assert spring_clock(_state(179, 112)) is None


def test_a_spring_that_does_not_show_yet_tells_nothing():
    first, other = (_at(160, 80, _springs(3, entry, 5)) for entry in (0, 13))
    assert first != other
    assert spring_clock(first) == (3, [None, 5])
    assert _worths(first) == _worths(other)


@pytest.mark.parametrize(
    "change",
    [{"level": 3}, {"screen": 1}, {"mario_alive": 0}, {"mario_jumping": 1}, {"mario_y": 104}],
)
def test_the_crossing_is_worked_out_only_there(change):
    here = _at(179, 112, _springs(30, 4, 9))
    assert _worths(here)
    assert _worths(here | change) is None


def test_without_a_spring_there_is_nothing_to_go_by():
    assert _worths(_at(179, 112, [])) is None


def test_a_spring_missing_when_one_was_due_leaves_nothing_to_go_by():
    # The last one came 70 frames ago, and the next would show by now.
    assert _worths(_at(179, 112, [_spring(70, 4)])) is None


def test_a_move_into_a_spring_or_off_an_end_is_worth_nothing():
    # A spring comes down on Mario in the next step.
    since = 75 - 2 - 60  # a bounce ends 75 frames after it came in, at x 142 to 157
    found = _at(153, 80, _springs(since, 8, 11))
    assert _worths(found)["noop"] == 0
    assert _worths(found | {"mario_x": 170})["noop"] > 0.8
    quiet = _springs(30, 4, 4)
    assert _worths(_at(187, 80, quiet), "right")["right"] == 0
    assert _worths(_at(173, 112, quiet), "left")["left"] == 0


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_values_stay_as_they_are():
    # Nets are trained on them.
    foot = [crossing_table(offset)[0, _on(FLOOR, FOOT_X), 0].mean() for offset in range(4)]
    assert foot == pytest.approx([0.8431, 0.8490, 0.8498, 0.8420], abs=2e-4)
    assert crossing_table(0)[:, TOP].min() == 1
    assert crossing_table(0)[:, DEAD].max() == 0


def test_a_look_follows_mario_between_the_pixels_and_rungs_that_ram_has():
    crossing = Crossing()
    crossing.worths(_at(179, 110, _springs(20, 4, 4), mario_on_ladder=1), "up")
    assert crossing.place == FIRST_LADDER
    crossing.worths(_at(179, 110, _springs(24, 4, 4), mario_on_ladder=1), "up")
    assert crossing.place == FIRST_LADDER + 4
    crossing.forget()
    crossing.worths(_at(179, 110, _springs(24, 4, 4), mario_on_ladder=1), "up")
    assert crossing.place == FIRST_LADDER


def test_the_best_moves_cross_the_ledge_on_paper():
    rng = random.Random(0)
    for _ in range(30):
        crossing, last, place = Crossing(), "noop", _on(FLOOR, 185)
        first = -rng.randrange(10, 60)
        came, now = {first: rng.randrange(16), first - 60: rng.randrange(16)}, 0
        while place != TOP:
            if now - max(came) >= 60:
                came[max(came) + 60] = rng.randrange(16)
            shown = [_spring(now - at, entry) for at, entry in sorted(came.items())[-2:]]
            x, y = (int(v) for v in SPOTS[place])
            ladder = int(FIRST_LADDER <= place < ON_LEDGE or place >= LAST_LADDER)
            worths = crossing.worths(_at(x, y, shown, mario_on_ladder=ladder), last)
            before, last = last, last if rng.random() < 0.25 else max(worths, key=worths.get)
            for frame, way in enumerate(WAYS[:, HELD[before], HELD[last], place], start=1):
                for at, entry in came.items():
                    age = now + frame - at
                    if age <= len(PATHS[entry]):
                        apart = np.abs(SPOTS[way] - PATHS[entry][age - 1])
                        assert not (apart[0] <= 5 and apart[1] <= 7)
            place, now = way, now + 4
            assert place != DEAD and now < 1600


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_games_springs_keep_to_the_clock_from_level_4_on():
    env = KillscreenEnv("dkong", frame_skip=1, sticky_action_prob=0.0)
    try:
        env.reset(seed=1)
        start_at(env, 4, ELEVATORS)
        clocks = []
        for _ in range(500):
            env.step(0)
            clocks.append(spring_clock(env.last_state))
        first = next(i for i, clock in enumerate(clocks) if clock)
        since = clocks[first][0]
        assert [clock[0] for clock in clocks[first:]] == [
            (since + i) % 60 for i in range(500 - first)
        ]
    finally:
        env.close()
