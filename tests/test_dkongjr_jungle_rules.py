import numpy as np
import pytest
from test_dkongjr_jungle import TERRAIN, _jaw, _state

from killscreen.dkongjr_jungle_forecast import HAND, forecast
from killscreen.dkongjr_jungle_rules import _ahead, rules_way, worths
from killscreen.dkongjr_rules import (
    DELAYS,
    LOOKS,
    NOWHERE,
    SETTLE,
    SLICE,
    TICK,
    TIMES,
    Danger,
    Node,
    chains,
    web,
)
from killscreen.dkongjr_vines import Hang, Stand, Stretch

FALLING = {"junior_falling": 1, "junior_faces_right": 0}


def on_vine(x, y, wait=0, **fields):
    return _state(x, y, junior_on_vine=1, junior_wait=wait, **fields)


def marios(x, y):
    return _jaw(x, y, "release_0")


def tracks(state, his):
    weights, marios, ways = forecast(state)
    return weights[marios == his], ways[marios == his]


def test_places_are_all_that_moves_can_be_asked_for():
    places = set(TERRAIN.places())
    assert {type(place) for place in places} == {Stand, Hang, Stretch}
    assert all(move.to in places for place in places for move in TERRAIN.moves(place))


def test_without_a_snapjaw_there_is_nothing_ahead():
    weights, his, ways = forecast(_state())
    assert not len(weights) and not len(his) and ways.shape == (0, 2, TIMES)


def test_a_red_snapjaw_goes_every_way_it_could_and_takes_a_vine_only_toward_him():
    red = _jaw(180, 72) | {"snapjaw_0_dir": 1}
    for y, down in ((200, True), (72, False)):
        weights, ways = tracks(_state(140, y, **red), False)
        assert weights.sum() == pytest.approx(1.0)
        assert ((ways[:, 1] > 80).any(1)).any() == down
        assert (ways[:, :, 0] == (180, 72)).all()


def test_his_snapjaws_step_down_where_the_top_floor_does():
    for y in (64, 69):  # before it and halfway down
        _, ways = tracks(_state(140, 72, **marios(151, y)), True)
        coming = ways[ways[:, 0, 0] > 0]
        assert len(coming) and (coming[:, 1, 3] == 72).all()


def test_the_next_one_comes_a_while_after_the_last():
    _, ways = tracks(_state(**marios(*HAND)), True)
    assert not (ways[:, 0, 1:] == HAND[0]).any(0)[: 130 // SLICE].any()
    assert (np.abs(ways[:, 0] - HAND[0]) < 5).any(0)[136 // SLICE : 160 // SLICE].any()


def test_a_chain_shows_him_at_every_look_until_the_next_one_begins():
    moves = web(TERRAIN).all
    nowhere = web(TERRAIN).point(NOWHERE)
    shown = (moves.path != nowhere).sum(1)
    assert (shown * SLICE + SLICE > moves.ticks * TICK).all()


def test_no_snapjaw_is_met_where_a_chain_has_ended():
    state = _state(24, 232, **marios(19, 238), **_jaw(43, 72))
    danger = Danger(web(TERRAIN).points, _ahead(state))
    assert not danger.touched[1][web(TERRAIN).point(NOWHERE)].any()


def test_a_stuck_action_carries_him_on_only_where_it_does_something():
    net = web(TERRAIN)
    place = Hang(6, 150, 1)
    by_action = {chain.action: chain for chain in chains(TERRAIN, Node(place, 0))}
    assert net.beyond(by_action["noop"]) == by_action["noop"].to
    down = by_action["down"].to
    assert net.beyond(by_action["down"]).place.y > down.place.y > place.y
    # He has to wait where a move to the side ends, though the same action would go on.
    reaching = chains(TERRAIN, Node(Stretch(6, 150, 1), 0))
    left = next(chain for chain in reaching if chain.action == "left")
    assert left.to == Node(Hang(6, 150, 1), SETTLE) and net.beyond(left) == left.to


def test_the_nodes_near_him_are_those_of_the_whole_screen():
    net = web(TERRAIN)
    nodes, moves = net.near(Stand(8, 192, -1))
    row = {(moves.start[i], moves.to[i]): i for i in range(len(moves.to))}
    every = {(net.all.start[i], net.all.to[i]): i for i in range(len(net.all.to))}
    for (start, to), i in row.items():
        whole = every[nodes[start], nodes[to]]
        beyond = net.all.beyond[whole]
        wanted = beyond if beyond in nodes else nodes[to]
        assert nodes[moves.beyond[i]] == wanted
        assert net.all.spot[nodes[start]] == moves.spot[start]


def test_he_goes_the_shortest_way_when_nothing_is_there():
    assert rules_way(_state(145, 64, junior_faces_right=0), "noop") == "left"
    assert worths(_state(60, 239)) == {}


def test_a_jump_needs_the_button_up():
    state = _state(192, 72, junior_faces_right=0, **marios(155, 72))
    assert rules_way(state, "left") == "jump_left"
    assert not rules_way(state, "jump_left").startswith("jump")


def test_he_stands_where_he_let_go_at_the_height_of_a_floor():
    assert worths(_state(197, 72, **FALLING))
    assert not worths(_state(197, 72, **FALLING, junior_jumping=1))
    assert not worths(_state(197, 60, **FALLING))


@pytest.mark.parametrize("wait", [4, 5, SETTLE])
def test_waiting_does_not_make_the_next_move_ready(wait):
    """The wait after a move to the side runs down only while a direction is held."""
    assert wait in DELAYS or any(delay > wait for delay in DELAYS)
    state = on_vine(163, 193, wait, **marios(163, 135))
    assert rules_way(state, "noop") != "noop"


def test_he_does_not_slide_after_a_snapjaw_that_a_stuck_step_would_reach():
    worth = worths(on_vine(107, 173, **marios(107, 183), junior_faces_right=0))
    assert worth["down"] > worth["noop"] + 50


def test_the_risk_of_a_step_too_far_counts_only_what_touches_him_there():
    net = web(TERRAIN)
    danger = Danger(net.points, _ahead(on_vine(107, 150, **marios(107, 160))))
    slip = danger.slip(net.all, net.all.spot)
    idle = net.all.waits | net.all.late
    assert slip.shape == (len(idle), len(LOOKS)) and not slip[idle].any() and slip[~idle].any()


def test_on_a_floor_there_is_nothing_to_wait_for():
    assert worths(_state(150, 72, junior_wait=3)) == worths(_state(150, 72))


def test_a_snapjaw_on_a_vine_without_known_stops_stays_there():
    _, ways = tracks(_state(**_jaw(100, 100), snapjaw_0_dir=4), False)
    assert (ways == np.array([100, 100])[:, None]).all()


def test_only_the_ones_that_are_out_are_followed():
    for gone in ({"release_0_x": 120, "release_0_y": 64}, {"release_0_active": 1}):
        assert not len(forecast(_state(**gone))[0])


def test_a_next_one_that_comes_after_the_look_is_left_out():
    weights, ways = tracks(_state(**marios(*HAND)), True)
    later = ways[:, 0, 0] == 0
    assert weights[later].sum() == pytest.approx(2 / 3)


def test_no_more_ways_than_bits_are_followed():
    many = {}
    for i in range(10):
        many |= _jaw(90 + 6 * i, 64, f"release_{i}")
    for i in range(5):
        many |= _jaw(150 + 9 * i, 72, f"snapjaw_{i}") | {f"snapjaw_{i}_dir": 1}
    assert len(forecast(_state(**many))[0]) == 64
