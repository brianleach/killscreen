import pytest

from killscreen.env import resolve_game
from killscreen.qbert_route import (
    AFTER_LANDING,
    BETWEEN,
    COLORS,
    CUBES,
    DISTANCE,
    HOPS,
    NUMBER,
    START,
    TARGET,
    cause_of_death,
    coily_hop,
    cube_at,
    disc_field,
    discs,
    landings_needed,
    on_pyramid,
    parts,
    rule,
    spot,
    step_to,
)

GAME = resolve_game("qbert")


def _state(**fields):
    state = dict.fromkeys(GAME.state_keys(), 0)
    state |= {"qbert_row": 1, "qbert_col": 1, "color_other": 1, "color_target": 2}
    return state | fields


def test_cubes_are_numbered_like_the_color_fields():
    assert len(CUBES) == len(COLORS) == 28
    assert all(NUMBER[r, c] == r * (r - 1) // 2 + c - 1 for r, c in CUBES)
    assert set(COLORS) <= set(GAME.state_keys())


def test_hops_from_the_top_an_edge_a_corner_and_the_middle():
    assert HOPS[NUMBER[1, 1]] == {"down_right": NUMBER[2, 1], "down_left": NUMBER[2, 2]}
    assert HOPS[NUMBER[4, 1]] == {
        "down_right": NUMBER[5, 1],
        "down_left": NUMBER[5, 2],
        "up_left": NUMBER[3, 1],
    }
    assert HOPS[NUMBER[7, 7]] == {"up_right": NUMBER[6, 6]}
    assert {m: CUBES[i] for m, i in HOPS[NUMBER[5, 3]].items()} == {
        "up_right": (4, 2),
        "down_right": (6, 3),
        "down_left": (6, 4),
        "up_left": (4, 3),
    }
    assert sum(len(ways) for ways in HOPS) == 2 * 42


def test_hops_go_the_way_their_names_say_on_the_screen():
    for i, ways in enumerate(HOPS):
        for move, to in ways.items():
            (x, y), (to_x, to_y) = spot(CUBES[i]), spot(CUBES[to])
            assert (to_y > y) == move.startswith("up")
            assert (to_x > x) == move.endswith("right")


def test_distances_count_hops():
    assert DISTANCE[NUMBER[1, 1]][NUMBER[7, 4]] == 6
    # Along a row it takes two hops for each cube.
    assert DISTANCE[NUMBER[7, 1]][NUMBER[7, 7]] == 12
    assert DISTANCE[NUMBER[3, 1]][NUMBER[3, 2]] == 2
    for a in range(28):
        assert DISTANCE[a][a] == 0
        assert all(DISTANCE[a][b] == DISTANCE[b][a] for b in range(28))
        assert all(DISTANCE[a][b] == 1 for b in HOPS[a].values())


def test_discs_are_reached_by_hopping_up_off_an_edge():
    assert disc_field((5, 1), "up_right") == "disc_right_4_pos"
    assert disc_field((5, 5), "up_left") == "disc_left_4_pos"
    assert disc_field((5, 1), "up_left") is None
    assert disc_field((7, 1), "down_right") is None
    assert not on_pyramid(step_to((5, 1), "up_right"))
    state = _state(disc_right_4_pos=0x1234, disc_left_0_pos=1)
    assert discs(state) == [(NUMBER[1, 1], "up_left"), (NUMBER[5, 1], "up_right")]


# Colours of one cube over up to six landings, seen in MAME: (level field, start, other,
# target, colours). The start colour comes first.
@pytest.mark.parametrize(
    ("level", "start", "other", "target", "colors"),
    [
        (0, 0, 2, 1, [0, 1, 1, 1]),
        (3, 1, 0, 2, [1, 2, 2, 2]),
        (4, 2, 1, 0, [2, 1, 0, 0]),
        (7, 1, 2, 0, [1, 2, 0, 0]),
        (8, 0, 2, 1, [0, 1, 0, 1]),
        (11, 1, 2, 0, [1, 0, 1, 0]),
        (12, 0, 1, 2, [0, 1, 2, 1]),
        (14, 1, 2, 0, [1, 2, 0, 2]),
        (16, 2, 1, 0, [2, 1, 0, 2]),
        (21, 1, 0, 2, [1, 0, 2, 1]),
        (25, 2, 1, 0, [2, 1, 0, 2]),
        (30, 1, 0, 2, [1, 0, 2, 1]),
        (34, 2, 1, 0, [2, 1, 0, 2]),
    ],
)
def test_landings_change_a_cube_as_seen_in_each_level(level, start, other, target, colors):
    by_part = {START: start, BETWEEN: other, TARGET: target}
    state = _state(level=level, color_start=start, color_other=other, color_target=target)
    part = START
    for color, following in zip(colors, colors[1:], strict=False):
        assert parts(state | {COLORS[0]: color})[0] == part
        part = rule(state)[part]
        assert by_part[part] == following


def test_landings_needed_by_level():
    assert [landings_needed(after) for after in AFTER_LANDING] == [
        (1, 1, 0),
        (2, 1, 0),
        (1, 1, 0),
        (2, 1, 0),
        (2, 1, 0),
    ]


def test_coily_goes_up_to_a_cube_level_with_him_and_to_its_side():
    assert coily_hop((5, 3), (7, 5)) == (6, 4)
    assert coily_hop((5, 3), (7, 3)) == (6, 3)
    assert coily_hop((5, 3), (7, 1)) == (6, 3)
    assert coily_hop((5, 3), (2, 1)) == (4, 2)
    assert coily_hop((5, 3), (4, 3)) == (4, 3)
    assert coily_hop((5, 3), (5, 5)) == (4, 3)
    assert coily_hop((5, 3), (5, 1)) == (4, 2)


def _enemy(slot, kind, x, y):
    return {
        f"enemy_{slot}_{k}": v
        for k, v in zip(("active", "kind", "x", "y"), (1, kind, x, y), strict=True)
    }


@pytest.mark.parametrize(
    ("fields", "cause"),
    [
        ({"qbert_row": 0, "qbert_col": 1}, "fell"),
        (_enemy(0, 49, 101, 102) | _enemy(3, 17, 120, 100), "coily"),
        (_enemy(0, 49, 160, 102) | _enemy(3, 17, 102, 100), "red ball"),
        (_enemy(2, 18, 102, 100) | _enemy(3, 33, 100, 100), "side walker"),
        (_enemy(2, 17, 102, 100) | _enemy(3, 33, 100, 100), "red ball"),
        ({}, "unknown"),
    ],
)
def test_the_cause_of_a_death_is_the_nearest_harmful_enemy(fields, cause):
    assert cause_of_death(_state(qbert_x=100, qbert_y=100) | fields) == cause


def test_cube_at_can_be_off_the_pyramid():
    assert not on_pyramid(cube_at(_state(qbert_row=4, qbert_col=0)))
