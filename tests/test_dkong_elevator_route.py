import os

import pytest

from killscreen.dkong_elevator_route import (
    CLEARED_STEP,
    DOWN_X,
    LIFT_TOP,
    LIFTS,
    SPRINGS,
    TABLE_LOW,
    UP_X,
    clear,
    elevator_reward,
    frames_left,
    guard,
    ledge_at,
    lift_heights,
    next_move,
    on_elevators,
    plain_walk,
    spring_path,
    spring_paths,
)
from killscreen.dkong_rom import motion_tables
from killscreen.dkong_route import DYING, PLAYING
from killscreen.dkong_start import ELEVATORS, start_at
from killscreen.env import KillscreenEnv, resolve_game

GAME = resolve_game("dkong")


def _state(x, y, fires=(), springs=(), lifts=(), **fields):
    """Lifts are (column, height Mario would stand at); springs are (x, y, place in the bounce)."""
    state = dict.fromkeys(GAME.state_keys(), 0)
    state |= {"mario_alive": 1, "step": PLAYING, "lives": 3, "level": 2, "screen": 3}
    state |= {"mario_x": x, "mario_y": y, "bonus_left": 60}
    for i, (fire_x, fire_y) in enumerate(fires):
        state |= {f"fireball_{i}_status": 1, f"fireball_{i}_x": fire_x, f"fireball_{i}_y": fire_y}
    for (on, sx, sy, arc), (at_x, at_y, place) in zip(SPRINGS, springs, strict=False):
        state |= {on: 1, sx: at_x, sy: at_y, arc: (TABLE_LOW + place) % 256}
    for (on, lift_x, lift_y), (column, height) in zip(LIFTS, lifts, strict=False):
        state |= {on: 1, lift_x: column, lift_y: height + LIFT_TOP}
    return state | fields


def _ride(x, y, column=DOWN_X):
    return _state(x, y, lifts=[(column, y)], mario_on_lift=1)


@pytest.mark.parametrize(
    ("change", "live"), [({}, True), ({"screen": 1}, False), ({"mario_alive": 0}, False)]
)
def test_the_screen_is_in_play_only_while_mario_can_be_moved(change, live):
    assert on_elevators(_state(27, 224) | change) == live


def test_the_way_gets_shorter_from_ledge_to_ledge():
    way = [
        (27, 224),
        (30, 184),
        (94, 128),
        (155, 152),
        (160, 120),
        (179, 112),
        (147, 80),
        (147, 48),
    ]
    costs = [frames_left(_state(x, y)) for x, y in way]
    assert costs == sorted(costs, reverse=True) and costs[-1] == 0
    # 21 px of floor to the ladder at 1.5 frames, and 32 px of ladder at 2.5.
    assert frames_left(_state(168, 80)) == 21 * 1.5 + 32 * 2.5
    assert frames_left(_state(147, 64, mario_on_ladder=1)) == 16 * 2.5


def test_a_spring_bounces_on_and_drops_past_the_top_ledge():
    # It comes in at x 3, and is at the foot of a bounce every 50 px.
    path = spring_path(3, 80, TABLE_LOW)
    assert path[0] == (5, 80 + motion_tables()["spring_arc"][0])
    assert [x for x, y in path if y == 80 and x < 200][:4] == [51, 53, 101, 103]
    assert path[99:103] == [(203, 80), (203, 83), (203, 86), (203, 89)]


def test_a_spring_seen_on_its_last_frame_on_the_ledge_drops():
    assert spring_path(203, 80, TABLE_LOW)[:2] == [(203, 83), (203, 86)]
    assert spring_path(3, 80, TABLE_LOW)[0] == (5, 80 + motion_tables()["spring_arc"][0])


def test_a_way_is_clear_when_the_springs_miss_it_however_late_he_starts():
    path = spring_path(3, 80, TABLE_LOW)
    way = [(101, 80)] * 40
    assert clear(way, [path], (0,), 0)
    assert not clear(way, [path], (0, 10), 0)


def test_lifts_are_told_apart_by_their_column():
    state = _state(27, 224, lifts=[(UP_X, 150), (DOWN_X, 130), (UP_X, 202)])
    assert lift_heights(state, UP_X) == [150, 202]
    assert lift_heights(state, DOWN_X) == [130]


@pytest.mark.parametrize(
    ("state", "move"),
    [
        (_state(23, 224), "right"),
        (_state(27, 224), "up"),
        (_state(27, 200, mario_on_ladder=1), "up"),
        (_state(27, 184), "right"),
        (_state(30, 184, lifts=[(UP_X, 164)]), "noop"),
        (_state(30, 184, lifts=[(UP_X, 150)]), "jump_right"),
        (_ride(51, 180, UP_X), "right"),
        (_ride(58, 140, UP_X), "noop"),
        (_ride(58, 130, UP_X), "jump_right"),
        (_state(82, 128), "right"),
        (_state(94, 128, lifts=[(DOWN_X, 100)]), "noop"),
        (_state(94, 128, lifts=[(DOWN_X, 108)]), "jump_right"),
        (_state(110, 115, mario_jumping=1), "right"),
        (_ride(123, 120), "jump_right"),
        (_ride(121, 130), "right"),
        (_ride(125, 136), "noop"),
        (_ride(125, 143), "jump_right"),
        (_ride(125, 160), "noop"),
        (_ride(121, 215), "jump_right"),
        (_state(155, 152), "up"),
        (_state(160, 120), "jump_right"),
        (_state(185, 112), "left"),
        (_state(160, 80), "left"),
    ],
)
def test_the_plain_way(state, move):
    assert next_move(state, None) == move


def test_mario_never_walks_where_two_sticks_take_him_off_the_down_lift():
    for x in range(108, 131):
        for y in range(110, 212):
            if guard(next_move(_ride(x, y), None), _ride(x, y), "noop") == "right":
                assert x + 3 * 8 / 3 <= DOWN_X + 11 + 1


@pytest.mark.parametrize(
    ("state", "move", "last", "kept"),
    [
        (_state(160, 120), "right", "noop", "right"),
        (_state(165, 120), "right", "noop", "noop"),
        (_state(146, 120), "left", "noop", "noop"),
        (_state(232, 200), "right", "noop", "right"),
        (_ride(125, 160), "right", "noop", "noop"),
        (_ride(113, 160), "left", "noop", "noop"),
        (_ride(119, 160), "left", "noop", "left"),
        (_ride(125, 160), "jump_right", "right", "jump_right"),
        (_state(160, 120), "jump_right", "jump_right", "noop"),
        (_state(165, 110, mario_jumping=1), "right", "noop", "right"),
    ],
)
def test_the_guard_keeps_mario_on_what_he_stands_on(state, move, last, kept):
    assert guard(move, state, last) == kept


def test_mario_waits_for_a_spring_over_the_ladder_to_the_top():
    path = spring_path(3, 80, TABLE_LOW)
    x, y = path[60]
    coming = _state(170, 80, springs=[(x, y, 11)])
    assert plain_walk(_state(170, 80), None, "noop") == "left"
    assert spring_paths(coming)[0][0] == path[61]
    assert plain_walk(coming, None, "noop") != "left"


def test_mario_jumps_a_fireball_that_comes_at_him_and_leaves_one_that_does_not():
    near = _state(82, 128, fires=[(100, 128)])
    came = _state(82, 128, fires=[(103, 128)])
    left = _state(82, 128, fires=[(97, 128)])
    assert next_move(near, came) == "jump_right"
    assert next_move(near, left) == "left"
    assert next_move(near, left, mind_fire=False) == "right"


def test_only_a_clear_and_a_lost_life_are_paid():
    state = _state(147, 60, mario_on_ladder=1)
    assert elevator_reward(state, _state(147, 58, mario_on_ladder=1)) == (0, False)
    assert elevator_reward(state, state | {"step": CLEARED_STEP}) == (10, True)
    assert elevator_reward(state, state | {"screen": 4, "step": 8}) == (10, True)
    assert elevator_reward(state, state | {"step": DYING, "mario_alive": 0}) == (-5, True)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_lifts_and_springs_go_where_they_are_predicted():
    env = KillscreenEnv("dkong", sticky_action_prob=0, start_delay_max_frames=0)
    try:
        env.reset(seed=0)
        start_at(env, 2, ELEVATORS)
        assert ledge_at(env.last_state["mario_x"], env.last_state["mario_y"]) == "A0"
        states = [env.last_state]
        for _ in range(130):
            env.step(0)
            states.append(env.last_state)
        springs = lifts = 0
        for before, after in zip(states[:-10], states[10:], strict=True):
            for on, x, y, arc in SPRINGS:
                path = spring_path(before[x], before[y], before[arc]) if before[on] else []
                if len(path) > 40:
                    assert (after[x], after[y]) == path[39]
                    springs += 1
            for on, x, y in LIFTS:
                to = before[y] + (-20 if before[x] == UP_X else 20)
                if before[on] and 97 <= to <= 247:
                    assert (after[x], after[y]) == (before[x], to)
                    lifts += 1
        assert springs > 100 and lifts > 400
    finally:
        env.close()
