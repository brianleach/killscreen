"""Q*bert's chances to live, on boards set by hand."""

from pathlib import Path

import numpy as np
import pytest

from killscreen.env import resolve_game
from killscreen.features import QbertView
from killscreen.qbert_forecast import (
    BALL_X,
    BALL_Y,
    WALKS,
    _chase,
    air_frames,
    chances,
    enemy_paths,
    snake_now,
)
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
    on = [round(chance[1], 3) for chance in chances(state)]
    return dict(zip(NAMES, on, strict=True))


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
    assert 0.25 < _on(_state(6, 3, **ball))["up_left"] < 0.5  # it may follow him down again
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
    coily = _state(5, 3, coily=2, frozen=1, freeze_timer=200, **_enemy(0, 49, (3, 1), timer=24))
    assert snake_now(coily) == (NUMBER[3, 1], NUMBER[3, 1], 208)
    assert _on(coily)["up_right"] == 1


def test_a_new_ball_may_come_down_on_the_two_cubes_of_row_2():
    soon = _state(1, 1, spawn_timer=1)
    assert _through(soon)["down_left"] == pytest.approx(0.65)
    assert _through(_state(1, 1))["down_left"] == 1
    assert _through(_state(1, 1, spawn_timer=1, frozen=1, freeze_timer=200))["down_left"] == 1


def test_coily_comes_after_him():
    coily = _enemy(0, 49, (3, 1), timer=24)
    beside = _on(_state(5, 3, coily=2, **coily))
    # He hops to (4, 2), where up-right leads.
    # A quarter of the time the game does not read the input, and he can think again.
    assert beside == dict.fromkeys(NAMES, 1) | {"up_right": 0.25}
    # His hops are worked out, not counted again as a ball's. The purple ball's are a ball's.
    assert enemy_paths(_state(5, 3, coily=2, **coily)) == []
    assert len(enemy_paths(_state(5, 3, coily=1, **coily))) == 1


def test_coily_goes_for_the_cube_q_bert_is_on_when_he_leaves():
    snake, air = (NUMBER[3, 2], NUMBER[3, 2]), air_frames(0, 49)
    # Q*bert hops from (5, 2) to (6, 3) and is in the air until frame 27.
    late = _chase((*snake, 30), NUMBER[5, 2], NUMBER[6, 3], 36, air)
    early = _chase((*snake, 20), NUMBER[5, 2], NUMBER[6, 3], 36, air)
    assert (late[0], early[0]) == (NUMBER[4, 3], NUMBER[4, 2])


def test_a_corner_with_coily_above_it_can_be_lived_through_but_not_for_long():
    cornered = _state(7, 1, coily=2, **_enemy(0, 49, (5, 1), timer=20))
    assert _through(cornered)["noop"] == 1
    assert set(_on(cornered).values()) == {0}
    # A disc there is a way out for later too, as long as the input is read in time.
    waits = chances(cornered | {"disc_right_6_pos": 0x1234})[0][1]
    assert 0.99 < waits < 1


def test_a_last_way_out_counts_for_less_because_the_input_may_not_be_read():
    # A ball is about to land on him: only a hop at once gets away.
    x, y = in_air((5, 3), (6, 3), 18, 26)
    ball = _enemy(2, 17, (6, 3), timer=0, x=round(x), y=round(y))
    on = _on(_state(6, 3, **ball))
    assert (on["noop"], on["up_right"]) == (0, 0.75)


def test_a_ball_hops_off_the_bottom_row_past_a_cube_beside_it():
    # It leaves (7, 4) as he comes, and is still over it when he gets there.
    ball = _enemy(2, 17, (7, 4), timer=16 + 20)
    assert _through(_state(6, 4, **ball))["down_left"] == 1
    assert _through(_state(6, 4, **ball))["down_right"] == 0
    x, y = in_air((7, 4), (8, 4), 2, 26)
    off = _enemy(2, 17, (8, 4), timer=0, x=round(x), y=round(y))
    assert _through(_state(7, 4, **off))["noop"] == 0


def test_coily_is_a_ball_until_he_lies_on_the_bottom_row():
    assert snake_now(_state(5, 3)) is None
    assert snake_now(_state(5, 3, coily=1, **_enemy(0, 49, (4, 2)))) is None
    lies = _state(6, 3, coily=1, **_enemy(0, 49, (7, 3), timer=20))
    assert snake_now(lies) == (NUMBER[7, 3], NUMBER[7, 3], 20)
    assert _through(lies)["down_right"] == 0
    hatched = lies | {"coily": 2}
    assert snake_now(hatched) == (NUMBER[7, 3], NUMBER[7, 3], 4)


def test_a_walker_goes_up_or_across():
    # From here its two hops end by the cubes that down-right and down-left lead to.
    walker = _enemy(1, 18, (1, 1), timer=17, x=64, y=58)
    through = _through(_state(6, 5, **walker))
    assert (through["down_right"], through["down_left"], through["up_right"]) == (0.5, 0.5, 1)


def test_coily_in_the_air_is_followed_from_where_he_is():
    # Halfway from (3, 1) to (4, 2); his timer says nothing until he lands.
    x, y = in_air((3, 1), (4, 2), 12, 24)
    flying = _state(5, 3, coily=2, **_enemy(0, 49, (4, 2), timer=0, x=round(x), y=round(y)))
    cube, before, leaves = snake_now(flying)
    assert (cube, before) == (NUMBER[4, 2], NUMBER[3, 1])
    assert leaves == pytest.approx(air_frames(0, 49) - 12 + 17, abs=2)
    assert _through(flying)["up_right"] == 0


def test_a_ball_that_is_dropping_in_lands_on_its_cube_of_row_2():
    x, _ = spot((2, 2))
    ball = _enemy(2, 17, (2, 2), timer=5, x=round(x), y=220)
    through = _through(_state(1, 1, **ball))
    assert (through["down_left"], through["down_right"]) == (0, 1)
    # From that height it is down in 12 frames, sooner than a hop from the top cube would be.
    ((_, ways),) = enemy_paths(_state(1, 1, **ball))
    for _, way in ways:
        assert way[6].tolist() == pytest.approx([x + BALL_X, spot((2, 2))[1] + BALL_Y])


def _walker_ways(hop, frame):
    """The ways of a walker from the left that is this far into its first hop."""
    x, y = WALKS[hop][frame] + (15, 34)
    walker = _enemy(1, 18, (1, 1), timer=1, x=int(x), y=int(y))
    ((_, ways),) = enemy_paths(_state(1, 1, **walker))
    return ways


def test_a_walker_that_has_just_left_may_be_on_either_hop():
    lands = {tuple(way[20]) for _, way in _walker_ways(1, 2)}
    assert {y for _, y in lands} == {34, 58}
    late = {tuple(way[6]) for _, way in _walker_ways(1, 30)}
    assert late == {(32, 58)}


def test_a_walker_still_coming_on_starts_from_its_first_place():
    walker = _enemy(1, 18, (1, 1), timer=1, x=5, y=20)
    ((_, ways),) = enemy_paths(_state(1, 1, **walker))
    # It gets there and stands before its first hop, which begins at frame 19.
    assert {tuple(way[10]) for _, way in ways} <= {(14, 33), (14, 34)}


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


def test_a_ball_on_its_landing_spot_has_landed():
    x, y = spot((5, 3))
    ball = _enemy(2, 17, (5, 3), timer=0, x=round(x + BALL_X), y=round(y + BALL_Y))
    ((_, ways),) = enemy_paths(_state(1, 1, **ball))
    assert {tuple(way[0]) for _, way in ways} == {(x + BALL_X, y + BALL_Y)}


def test_the_values_are_the_same_to_the_last_bit():
    """240 made-up boards of all rounds and enemies. The values are those of the plain loop over
    every frame that came first (commit 85ee727). Trained nets depend on them, so a change here
    means training again. The chances are pinned before the view rounds them to 32 bits."""
    saved = np.load(Path(__file__).parent / "fixtures" / "qbert_view.npz")
    keys, view = saved["keys"].tolist(), QbertView()
    for row, numbers in enumerate(saved["states"].tolist()):
        state = dict(zip(keys, numbers, strict=True))
        assert np.array(chances(state)).tobytes() == saved["chances"][row].tobytes(), f"row {row}"
        assert view.observe(state).tobytes() == saved["values"][row].tobytes(), f"row {row}"
