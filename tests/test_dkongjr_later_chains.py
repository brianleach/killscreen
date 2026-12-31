import os
from pathlib import Path

import numpy as np
import pytest
from test_dkongjr_chains_route import HOME, RIGHT, state_at

from killscreen.dkongjr_chains_route import BIRDS, CHAIN_X, KEY_Y, keys
from killscreen.dkongjr_chains_view import ChainsView, chains_feature_count
from killscreen.dkongjr_later_chains import (
    CLIMBS,
    HIGH,
    LOOK,
    NOOP,
    PLACES,
    STEP,
    TIMES,
    UP,
    YS,
    bird_tracks,
    dangers,
    downward,
    jaw_tracks,
    later_way,
    later_worths,
    on_later_chains,
    reckonings,
    turns_at,
)
from killscreen.dkongjr_later_view import SHOWN, LaterChainsView, later_feature_count
from killscreen.dkongjr_start import CHAINS, start_at
from killscreen.dkongjr_views import JR_SCREENS, JrViews, joined_modes
from killscreen.env import KillscreenEnv, resolve_game

FIXTURE = Path(__file__).parent / "fixtures" / "dkongjr_later_view.npz"
NAMES = resolve_game("dkongjr").action_names()


def later(x, y, home=(), **more):
    """Junior on the chains of level 2."""
    return state_at(x, y, home, **(LEVEL_2 | more))


LEVEL_2 = {"level": 2, "difficulty": 5, "bonus_timer": 100, "junior_wait": 0, "junior_falling": 0}
LEVEL_2 |= {"bonus_left": 40}


def bird_fields(birds):
    fields = {}
    for slot, where in birds.items():
        fields |= zip(BIRDS[slot], (1, *where), strict=True)
    return fields


def way_of(track, frame):
    return track.way[:, frame // STEP].tolist()


def test_only_the_chains_after_level_1():
    assert on_later_chains(later(55, 200))
    assert not on_later_chains(later(55, 200, level=1))
    assert not on_later_chains(later(55, 200, step=13))


def test_the_rows_go_by_slot_and_one_by_juniors_height():
    state = later(55, 200)
    assert [turns_at(state, slot) for slot in range(8)] == [112, 96, 120, 104, 120, 112, 120, 120]
    heights = (85, 86, 87, 100, 121, 122)
    assert [turns_at(later(55, y), 6) for y in heights] == [120, 88, 88, 99, 120, 120]


@pytest.mark.parametrize(
    ("bird", "frame", "where"),
    [
        ((222, 95, 4), 60, [168, 99]),  # it turns at his height
        ((222, 110, 4), 60, [173, 120]),  # it is past his height
        ((31, 130, 8), 60, [50, 171]),  # his height now says nothing of where it turned
        ((224, 180, 16), 100, [181, 237]),
        ((100, 104, 0), 100, [31, 135]),
        ((100, 229, 0), 60, [40, 229]),
    ],
)
def test_the_bird_that_seeks_him_flies_on_from_where_it_is(bird, frame, where):
    track = bird_tracks(later(55, 100, birds={6: bird}))[0]
    assert way_of(track, frame) == pytest.approx(where, abs=2)


def test_the_next_bird_takes_the_first_free_slot():
    everywhere = {slot: (100, 66, 1) for slot in range(8)}
    assert len(bird_tracks(later(55, 200, birds=everywhere, bonus_timer=40))) == 8
    # Slot 3's bird is gone in 32 frames.
    tracks = bird_tracks(later(55, 200, birds=everywhere | {3: (40, 221, 0)}, bonus_timer=40))
    assert len(tracks) == 9
    assert way_of(tracks[8], 36)[0] < 0 and way_of(tracks[8], 60) == [96, 66]
    assert way_of(tracks[8], 236) == [212, 104]


def jaws(*where):
    return jaw_tracks(later(55, 200, jaws=where))


def test_a_snapjaw_goes_down_and_up_a_third_as_fast():
    (track,) = jaws((91, 150, 4))
    assert way_of(track, 40) == pytest.approx([91, 185])
    assert way_of(track, 200) == pytest.approx([91, 224 - (200 - 74 / 0.875) * 0.875 / 3])


def test_at_the_top_each_chain_is_a_toss():
    tracks = jaws((100, 64, 2))
    assert [(t.odds, way_of(t, 40)[0]) for t in tracks[:3]] == [(0.5, 91), (0.25, 67), (0.125, 65)]
    assert sum(t.odds for t in tracks) <= 1
    # Far along the row it is not followed.
    assert len(jaws((220, 64, 2))) == 5
    # At the end of the row it turns round.
    assert way_of(jaws((30, 64, 2))[0], 60) == [43, pytest.approx(64 + 60 * 0.875 - 25)]


def test_a_climbing_snapjaw_goes_on_along_the_top():
    up, *on = jaws((91, 70, 8))
    assert up.odds == 1 and way_of(up, 40)[0] < 0
    assert on[0].odds == 0.5 and way_of(on[0], 100)[0] == 115


def test_a_new_snapjaw_leaps_first_and_a_slow_one_hardly_ever_goes_down():
    assert {way_of(track, 80)[0] > 91 for track in jaws((66, 62, 0))} == {True, False}
    assert jaws((100, 64, 0))[0].odds < 0.2


def test_a_snapjaw_not_set_up_yet_is_none():
    assert jaws((0, 56, 0)) == []


def test_a_bird_is_certain_and_a_toss_is_not():
    state = later(55, 200, birds={0: (59, 195, 0)}, jaws=[(150, 64, 2)])
    birds, toss = dangers(bird_tracks(state)), dangers(jaw_tracks(state))
    assert birds[0, 2].max() == 1 and birds[0, 12].max() == 0
    assert 0 < toss.max() < 0.5


def test_past_a_hanging_key_he_slides_fast_and_drags_a_raised_one():
    heights = keys(later(55, 200, block_1_y=150))
    slide, cost = downward(heights)
    low, high = np.searchsorted(YS, [180, 218])
    cells = slide.cell - np.arange(PLACES)[:, None] * (len(YS) + 1) - np.arange(len(YS))
    # Chain 7 has a key at the bottom, chain 6 none, and chain 0 one halfway.
    assert (cells[21, low], cells[21, high], cells[18, high]) == (3, 5, 3)
    assert cost[0, np.searchsorted(YS, 150)] > 0 == cost[18].max() == cost[21].max()
    assert KEY_Y > 150 and CLIMBS[1] > CLIMBS[0]


@pytest.mark.parametrize(
    ("state", "move"),
    [
        (later(55, 230), "up"),
        # Below a row that a bird is coming along he waits.
        (later(55, 190, birds={0: (5 + 31, 163, 2)}, block_1_y=174), "stay"),
        (later(55, 190, birds={0: (150, 163, 2)}, block_1_y=174), "up"),
        # A snapjaw comes down on him.
        (later(55, 170, jaws=[(43, 150, 4)], block_1_y=154), "aside"),
        # The key over him is home, the others are not.
        (later(55, 97, home=(0,), birds={1: (150, 96, 0)}), "right"),
    ],
    ids=["starts", "bird comes", "bird past", "snapjaw", "next keys"],
)
def test_he_climbs_where_nothing_will_be(state, move):
    moves = {"stay": ("noop", "down"), "aside": ("left", "right", "down")}.get(move, (move,))
    assert later_way(state, "noop") in moves


@pytest.mark.parametrize(("x", "faces", "off"), [(43, RIGHT, "left"), (211, 0, "right")])
def test_he_never_lets_go_of_the_outer_chains_high_up(x, faces, off):
    worths = later_worths(later(x, 150, faces=faces), "noop")
    assert worths[off] > min(worths.values()) + 1000
    low = later_worths(later(x, 230, faces=faces), "noop")
    assert low[off] < min(low.values()) + 1000


@pytest.mark.parametrize(("x", "back", "off"), [(31, "right", "left"), (223, "left", "right")])
def test_past_an_end_chain_he_moves_back(x, back, off):
    for y, cost in ((237, 300), (150, 1000)):
        state = later(x, y, faces=RIGHT if x > 200 else 0)
        worths = later_worths(state, "noop")
        assert later_way(state, "noop") == back and worths[off] > worths[back] + cost
        assert LaterChainsView().observe(state, "noop").any()


def test_what_an_action_does_waits_after_a_move_aside():
    bird = {0: (100, 163, 2)}
    free = later_worths(later(103, 188, birds=bird), "noop")
    waits = later_worths(later(103, 188, birds=bird, junior_wait=12), "noop")
    assert waits["down"] != free["down"] and waits["noop"] == pytest.approx(free["noop"], rel=0.1)


def test_with_the_last_keys_home_nothing_is_left():
    last = later(151, 100, home=(0, 2, 3, 7), block_2_y=92, block_4_y=92)
    assert min(later_worths(last, "noop").values()) < 100
    assert HOME < 92
    # What comes after that does not matter.
    birds = {1: (222, 90, 4), 3: (222, 90, 4)}
    assert later_worths(last | bird_fields(birds), "up")["up"] == later_worths(last, "up")["up"]


def test_he_slides_under_the_keys_before_he_pushes_them():
    above, under = (min(later_worths(later(55, y), "noop").values()) for y in (205, 230))
    assert above < under + 100


def test_a_climb_beside_the_keys_does_not_push_them():
    values = reckonings(later(55, 230))[0].values
    assert np.array_equal(values[UP][1, 0, 4], values[UP][0, 0, 4])
    assert not np.array_equal(values[NOOP][1, 0, 4], values[NOOP][0, 0, 4])


def test_he_minds_dragging_a_key_down():
    worths = later_worths(later(55, 150, block_1_y=150), "noop")
    assert worths["down"] > worths["noop"] + 30


def test_on_the_floor_he_jumps_where_a_chain_is_near():
    assert later_way(later(48, 240, vine=0), "noop") == "jump"
    # The button has to come up first.
    assert later_way(later(48, 240, vine=0), "jump") == "noop"
    walks = later_worths(later(77, 240, vine=0, faces=RIGHT), "noop")
    assert "jump" not in walks and min(walks, key=walks.get) in ("left", "right")


def test_from_the_floors_end_the_far_chains_are_out_of_reach():
    worths = later_worths(later(18, 240, vine=0), "noop")
    assert set(worths) == {"right", "noop"} and worths["right"] < worths["noop"]


def test_on_the_floor_he_does_not_walk_into_a_bird():
    on_right = later_worths(later(77, 240, vine=0, birds={2: (110, 237, 0)}), "noop")
    free = later_worths(later(77, 240, vine=0, birds={3: (110, 221, 0)}), "noop")
    assert on_right["right"] > free["right"] + 1000


def test_in_the_air_there_is_nothing_to_choose():
    for change in ({"junior_jumping": 1}, {"junior_falling": 1}):
        state = later(48, 230, vine=0) | change
        assert later_worths(state, "noop") == {} and later_way(state, "up") == "noop"


def test_the_view_is_the_chains_view_and_what_each_move_is_worth():
    state = later(55, 230)
    seen = LaterChainsView().observe(state, "up")
    size = chains_feature_count()
    assert seen.shape == (later_feature_count(),) and seen.dtype == np.float32
    assert np.array_equal(seen[:size], ChainsView().observe(state, "up"))
    rows = seen[size + 2 : -1].reshape(len(SHOWN), 3)
    worths = later_worths(state, "up")
    assert SHOWN[int(np.argmin(rows[:, 2]))] == min(worths, key=worths.get)
    assert rows[SHOWN.index("jump")].tolist() == [0, 1, 1]
    assert not LaterChainsView().observe(state | {"level": 1}, "up").any()


def test_the_values_are_the_same_to_the_last_bit():
    """300 made-up states. Trained nets depend on the values, so a change here means training
    again."""
    saved = np.load(FIXTURE)
    fields, view = saved["keys"].tolist(), LaterChainsView()
    assert saved["values"].shape == (300, later_feature_count())
    for row, numbers in enumerate(saved["states"].tolist()):
        state = dict(zip(fields, numbers, strict=True))
        now = view.observe(state, NAMES[saved["held"][row]])
        assert now.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_the_later_chains_have_a_net_of_their_own_only_where_it_was_joined():
    assert list(JR_SCREENS)[3] == "jr_later_chains"
    three = "jr_jungle+jr_chains+jr_springboard"
    four = three + "+jr_later_chains"
    assert four in joined_modes(list(JR_SCREENS))
    for mode, turns in ((three, [2, 2]), (four, [2, 4])):
        views = JrViews(mode)
        states = (later(55, 200, level=1), later(55, 200))
        assert [views.observe(s, "noop")["turn"].tolist() for s in states] == [[t] for t in turns]


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_birds_and_the_rules_hold_in_the_game():
    env = KillscreenEnv(
        "dkongjr", sticky_action_prob=0, start_delay_max_frames=0, obs_mode="jr_later_chains"
    )
    try:
        env.reset(seed=651990)
        obs, _ = start_at(env, 2, CHAINS)
        assert obs.any()
        states, tracks, keys_left = [], [], []
        for step in range(150):
            state = env.last_state
            states.append(state)
            keys_left.append(state["keys_left"])
            if step == 80:
                tracks = bird_tracks(state)
            last = NAMES[env._last_action]
            assert np.array_equal(obs, LaterChainsView().observe(state, last))
            obs = env.step(NAMES.index(later_way(state, last)))[0]
        assert min(keys_left) == max(keys_left)  # the game stands still as a key goes home
        for frame in range(0, LOOK, 40):
            state = states[80 + frame // STEP]
            shown = [
                [state[f"bird_{i}_x"], state[f"bird_{i}_y"]]
                for i in range(8)
                if state[f"bird_{i}_active"]
            ]
            ahead = [way_of(track, frame) for track in tracks if way_of(track, frame)[0] > 0]
            assert np.abs(np.array(sorted(ahead)) - np.array(sorted(shown))).max() <= 4
        assert len(CHAIN_X) == 8 and TIMES * STEP > LOOK and HIGH == YS[0]
    finally:
        env.close()
