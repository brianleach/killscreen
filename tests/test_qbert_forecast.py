"""Q*bert's chances to live, on boards set by hand."""

import pytest

from killscreen.env import resolve_game
from killscreen.qbert_forecast import air_frames, chances, enemy_paths, snake_now
from killscreen.qbert_route import CUBES, MOVES, NUMBER, State, in_air, spot

NAMES = ("noop", *MOVES)


def _state(row, col, **fields) -> State:
    """Q*bert ready on a cube of round 1, nobody else about and the next arrival far off."""
    state = dict.fromkeys(resolve_game("qbert").state_keys(), 0)
    return state | {"spawn_timer": 500, "qbert_row": row, "qbert_col": col} | fields


def _enemy(slot, kind, at, timer=16, **fields):
    x, y = spot(at)
    enemy = {"active": 1, "kind": kind, "x": round(x), "y": round(y), "timer": timer}
    enemy |= {"row": at[0], "col": at[1]} | fields
    return {f"enemy_{slot}_{key}": value for key, value in enemy.items()}


def _through(state):
    return {name: chance[0] for name, chance in zip(NAMES, chances(state), strict=True)}


def _on(state):
    return {name: chance[1] for name, chance in zip(NAMES, chances(state), strict=True)}


def test_only_the_edge_kills_on_an_empty_pyramid():
    assert _on(_state(5, 3)) == dict.fromkeys(NAMES, 1)
    assert [name for name, chance in _on(_state(7, 1)).items() if chance] == ["noop", "up_left"]
    assert _on(_state(5, 1))["up_right"] == 0
    assert _on(_state(5, 1, disc_right_4_pos=0x1234))["up_right"] == 1
    assert set(_on(_state(0, 0)).values()) == {0}  # on a disc or in a fall


def test_a_ball_falls_to_either_side_with_even_chance():
    # It stands above the cube that up-left leads to, and comes down there or on the next one.
    ball = _enemy(2, 17, (4, 3), timer=16)
    through = _through(_state(6, 3, **ball))
    assert through == dict.fromkeys(NAMES, 1) | {"up_left": 0.5}
    assert _on(_state(6, 3, **ball))["up_left"] == 0.25  # it may follow him down again
    assert _through(_state(6, 3, **ball | {"enemy_2_kind": 0})) == dict.fromkeys(NAMES, 1)


def test_a_ball_in_the_air_comes_down_where_it_is_headed():
    x, y = in_air((4, 3), (5, 3), 4)
    ball = _enemy(2, 17, (5, 3), timer=0, x=round(x), y=round(y))
    assert _through(_state(6, 3, **ball))["up_left"] == 0
    assert _through(_state(6, 3, **ball))["up_right"] == 1


def test_frozen_enemies_stay_where_they_are():
    ball = _enemy(2, 17, (5, 3), timer=16)
    assert _through(_state(6, 3, **ball))["up_left"] == 0.5
    frozen = _through(_state(6, 3, frozen=1, freeze_timer=200, **ball))
    assert frozen == dict.fromkeys(NAMES, 1) | {"up_left": 0}


def test_a_new_ball_may_come_down_on_the_two_cubes_of_row_2():
    soon = _state(1, 1, spawn_timer=1)
    assert _through(soon)["down_left"] == pytest.approx(0.65)
    assert _through(_state(1, 1))["down_left"] == 1
    assert _through(_state(1, 1, spawn_timer=1, frozen=1, freeze_timer=200))["down_left"] == 1


def test_coily_comes_after_him():
    coily = _enemy(0, 49, (3, 1), timer=24)
    beside = _on(_state(5, 3, coily=2, **coily))
    # He hops to (4, 2), where up-right leads.
    assert beside == dict.fromkeys(NAMES, 1) | {"up_right": 0}


def test_a_corner_with_coily_above_it_can_be_lived_through_but_not_for_long():
    cornered = _state(7, 1, coily=2, **_enemy(0, 49, (5, 1), timer=20))
    assert _through(cornered)["noop"] == 1
    assert set(_on(cornered).values()) == {0}


def test_coily_is_a_ball_until_he_lies_on_the_bottom_row():
    assert snake_now(_state(5, 3)) is None
    assert snake_now(_state(5, 3, coily=1, **_enemy(0, 49, (4, 2)))) is None
    lies = _state(6, 3, coily=1, **_enemy(0, 49, (7, 3), timer=20))
    assert snake_now(lies) == (NUMBER[7, 3], NUMBER[7, 3], 20)
    assert _on(lies)["down_right"] == 0
    hatched = lies | {"coily": 2}
    assert snake_now(hatched) == (NUMBER[7, 3], NUMBER[7, 3], 4)


def test_a_walker_goes_up_or_across():
    # From here its two hops end by the cubes that down-right and down-left lead to.
    walker = _enemy(1, 18, (1, 1), timer=17, x=64, y=58)
    through = _through(_state(6, 5, **walker))
    assert (through["down_right"], through["down_left"], through["up_right"]) == (0.5, 0.5, 1)


def test_all_the_ways_of_an_enemy_add_up_to_one():
    state = _state(1, 1, level=2, **_enemy(1, 19, (1, 1), timer=16, x=172, y=34))
    state |= _enemy(2, 16, (3, 2), timer=20)
    paths = enemy_paths(state)
    assert [len(ways) for _, ways in paths] == [8, 16]
    for _, ways in paths:
        assert sum(chance for chance, _ in ways) == pytest.approx(1)


def test_later_rounds_keep_the_last_time_in_the_air():
    assert (air_frames(1, 16), air_frames(1, 17)) == (44, 26)
    assert air_frames(30, 16) == 23 and len(CUBES) == 28
