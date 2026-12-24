import os

import numpy as np
import pytest
from test_dkong_rivet_route import _state

from killscreen.dkong_rivet_forecast import PLANS
from killscreen.dkong_rivet_route import MOVES, RIVET_BIT, frames_left
from killscreen.dkong_rivet_view import (
    PARTS,
    RivetView,
    rivet_feature_count,
    rivet_feature_counts,
)
from killscreen.env import KillscreenEnv
from killscreen.features import dkong_feature_count


def _parts(values):
    """The view split into its named parts."""
    ends = np.cumsum([width for _, width in PARTS])
    return dict(zip((name for name, _ in PARTS), np.split(values, ends[:-1]), strict=True))


def _see(state, before=None, last="noop"):
    view = RivetView()
    if before:
        view.observe(before, "noop")
    return _parts(view.observe(state, last))


def _near(values):
    return pytest.approx(values, abs=1e-6)


def test_each_part_is_as_wide_as_it_says():
    # The nets trained so far read the first 214 or 322 values.
    assert {214, 322, 377} < set(rivet_feature_counts())
    assert rivet_feature_count() == 431
    fires = [(120, 158), (80, 158)]
    for state in (
        _state(100, 160, fires=fires),
        _state(63, 240),
        _state(163, 180, mario_on_ladder=1),
        _state(60, 80, [0]),
    ):
        view = RivetView()
        assert view.observe(state, "noop").shape == (431,)
        for name, width in PARTS:
            assert len(getattr(view, f"_{name}")()) == width


def test_the_view_shows_mario_his_last_move_and_the_rivets():
    state = _state(102, 159, [0, 7], bonus_left=8, mario_jumping=1, mario_jump_frames=21)
    mario = _see(state, _state(99, 160), last="jump_right")["mario"]
    assert mario[:5].tolist() == [0, 0, 1, 0, 0]
    assert mario[5:11].tolist() == _near([102 / 255, 1 / 40, 0, 1, 0.5, 0])
    assert mario[11:15].tolist() == _near([0.5, -0.1, 0, 0])
    assert mario[15:23].tolist() == [float(move == "jump_right") for move in MOVES]
    assert mario[23:].tolist() == _near([1, 0, 0, 0, 0, 0, 0, 1, 2 / 8, 8 / 50, 1])


def test_the_view_counts_the_steps_a_hammer_was_held():
    view = RivetView()
    for steps in (1, 2, 3):
        seen = _parts(view.observe(_state(100, 160, mario_hammer=1), "noop"))["mario"]
        assert seen[13:15].tolist() == _near([1, steps / 150])
    assert _parts(view.observe(_state(100, 160), "noop"))["mario"][13:15].tolist() == [0, 0]


def test_the_view_shows_gaps_and_rivets_on_each_side():
    gap_on_the_left = [i for i in range(8) if i != RIVET_BIT[2, 75]]
    floor = _see(_state(90, 160, gap_on_the_left))["floor"]
    left, right = floor[:19], floor[19:38]
    assert left[:7].tolist() == _near([1, 0.1, 15 / 32, 1, 0, 1, 0])
    assert left[7:11].tolist() == [0, 1, 1, 1]
    assert right[:7].tolist() == [0, 1, 1, 1, 0, 0, 0]
    assert right[7:11].tolist() == _near([1, 89 / 150, 1, 1])
    assert _see(_state(75, 160))["floor"][38:].tolist() == [1, 1]
    assert _see(_state(75, 160, gap_on_the_left))["floor"][38:].tolist() == [0, 1]


def test_the_view_shows_floor_ends_and_kong():
    end = _see(_state(221, 160))["floor"][19:38]
    assert end[11:16].tolist() == _near([5 / 200, 5 / 32, 5 / 8, 1, 1])
    assert end[16:].tolist() == [0, 1, 1]
    kong = _see(_state(94, 80))["floor"][19:38]
    assert kong[16:].tolist() == _near([1, 0.1, 0.5])


def test_the_view_shows_ladders_with_the_fireballs_at_them():
    # On floor 2 the ladders up are at x 43, 123 and 211.
    ladders = _see(_state(121, 160, fires=[(123, 140)]))["ladders"]
    assert ladders[:3].tolist() == _near([1, 2 / 16, 0.5])
    left, right = ladders[3:8], ladders[8:13]
    assert left[:2].tolist() == _near([1, 78 / 150])
    assert left[4] == 1
    assert right[:2].tolist() == _near([1, 2 / 150])
    assert right[4] == 0
    top = _see(_state(171, 80))["ladders"]
    assert top[:13].tolist() == [0, 1, 1] + [0, 1, 1, 1, 1] * 2


def test_the_view_shows_the_way_on():
    state = _state(100, 160, [RIVET_BIT[2, 179]])
    route = _see(state)["route"]
    assert route[:8].tolist() == [float(move == "right") for move in MOVES]
    assert route[8] == pytest.approx(frames_left(state) / 1500)
    # Three frames more to turn back a pixel, and nothing for going on.
    assert route[10:].tolist() == _near([0.03, 0, 1, 1])
    climbing = _see(_state(163, 180, [RIVET_BIT[2, 179]], mario_on_ladder=1))["route"]
    assert climbing[10:12].tolist() == [1, 1]
    assert climbing[13] == 0 < climbing[12]


def test_the_view_shows_fireballs_nearest_first_and_their_speed():
    before = _state(100, 160, fires=[(60, 158), (123, 158)])
    fires = _see(_state(102, 160, fires=[(60, 158), (120, 158)]), before)["fireballs"]
    first, second = fires[:16], fires[16:32]
    assert first[:7].tolist() == _near([1, 18 / 120, 18 / 32, -2 / 120, -2 / 32, -0.5, 0])
    # On his floor, not at his nearest ladder (x 91) nor on one, closing in, five pixels nearer.
    assert first[7:12].tolist() == _near([1, 0, 0, 1, -0.5])
    assert first[12:].tolist() == [1, 1, 1, 1]
    assert second[:2].tolist() == _near([1, -42 / 120])
    assert second[12:].tolist() == [0, 0, 0, 1]
    assert not fires[32:80].any()
    left, right = fires[80:86], fires[86:92]
    # He walks away from the one on the left, and meets the other in 3.6 steps.
    assert left.tolist() == _near([1, 42 / 120, 1, 0, 1, 1])
    assert right.tolist() == _near([1, 18 / 120, 18 / 32, -0.5, 3.6 / 30, 1])


def test_the_view_does_not_take_a_reused_slot_for_a_fast_fireball():
    before, state = _state(100, 160, fires=[(60, 158)]), _state(100, 160, fires=[(80, 158)])
    assert _see(state, before)["fireballs"][5:7].tolist() == [0, 0]


def test_the_view_shows_the_plain_walk():
    seen = _see(_state(100, 160, [RIVET_BIT[2, 179]], [(120, 158)]))["plain_walk"]
    assert seen.tolist() == [float(move == "jump_right") for move in MOVES]


def _fire(slot=0, **fields):
    return {f"fireball_{slot}_{key}": value for key, value in fields.items()}


def test_the_view_shows_what_the_game_noted_for_a_fireball():
    up = _fire(way=8, base=180, wait=3, end=128) | _fire(1, way=2, base=160, wait=43)
    seen = _see(_state(100, 160, fires=[(91, 178), (130, 158)], **up))
    climber, walker = seen["records"][:13], seen["records"][13:26]
    assert climber[:6].tolist() == _near([0, 0, 0, 1, 3 / 43, 1])
    assert climber[6:].tolist() == _near([20 / 120, 20 / 32, 0, 0, 1, -40 / 120, 0])
    assert walker[:6].tolist() == [1, 0, 0, 0, 1, 0]
    assert walker[6:].tolist() == [0, 0, 1, 1, 0, 0, 0]
    assert seen["reach"][:8].tolist() == _near([0, 3 / 4, 0, 0, 1, 2 / 4, 1, 0])
    assert seen["walkers"].tolist() == _near([0, 1, 1, 30 / 120])
    assert seen["ways"][[0, 1, 4, 5]].tolist() == [0, 0, 0, 1]


def test_a_gap_cuts_a_fireball_off():
    gap = [i for i in range(8) if i != RIVET_BIT[2, 75]]
    seen = _see(_state(100, 160, gap, [(60, 158)], **_fire(base=160)))
    assert seen["reach"][3] == 1 and seen["walkers"][0] == 0
    assert _see(_state(100, 160, fires=[(60, 158)], **_fire(base=160)))["walkers"][0] == 1


def test_the_view_shows_the_next_fireball_and_the_hammers():
    fields = {"frame_clock": 40, "hammer_0_there": 1, "hammer_1_there": 1, "hammer_1_used": 1}
    seen = _see(_state(100, 160, fires=[(60, 158)], **fields))
    assert seen["spawn"].tolist() == _near([40 / 255, 1, 1, 0.2])
    assert seen["hammers"].tolist() == _near([1, -0.32, -1, 0, 1, 0, 24 / 200, 0.75, 0.25, 0])
    full = _see(_state(140, 160, fires=[(60, 158)] * 5, **fields))["spawn"]
    assert full.tolist() == [1, 0, -1, 1]


def test_the_view_counts_standing_and_steps_on_the_ground():
    view = RivetView()
    for x in (100, 103, 106):
        waiting = _parts(view.observe(_state(x, 160), "jump"))["waiting"]
    assert waiting[:3].tolist() == _near([2 / 40, 2 / 200, 1])
    assert _parts(view.observe(_state(109, 160), "noop"))["waiting"][:3].tolist() == [0, 0, 0]
    view.observe(_state(109, 150, mario_jumping=1), "jump")
    assert _parts(view.observe(_state(109, 160), "noop"))["waiting"][3:].tolist() == [0.25, 1]


def test_the_view_counts_the_steps_without_progress():
    # The last rivet is to the right: walking left and back gets Mario no further.
    view, last = RivetView(), [RIVET_BIT[2, 179]]
    for x in (100, 90, 100, 104):
        progress = _parts(view.observe(_state(x, 160, last), "noop"))["progress"]
    assert progress.tolist() == _near([3 / 40, 3 / 200])
    assert not _parts(view.observe(_state(108, 160, last), "noop"))["progress"].any()


def test_the_view_shows_the_odds_of_each_plan_and_of_the_way_on():
    fires = [(130, 158)]
    seen = _see(_state(100, 160, [RIVET_BIT[2, 179]], fires, **_fire(base=160, way=2, wait=43)))[
        "plans"
    ].reshape(-1, 3)
    # The way on is to the right, into it. To the left a gap ends the floor, so it comes later.
    assert seen[PLANS.index("walk_right")].tolist() == seen[-1].tolist()
    assert seen[-1][0] == 1 and seen[-1][2] < 0.5
    assert seen[PLANS.index("walk_left")].tolist() == _near([0, 0.375, 94 / 96])


@pytest.mark.parametrize(
    "change", [{"screen": 1}, {"mario_alive": 0}, {"step": 0x0D}, {"rivets_left": 0}]
)
def test_the_view_is_empty_and_forgets_while_mario_is_not_in_play(change):
    view = RivetView()
    view.observe(_state(100, 160, mario_hammer=1), "noop")
    assert not view.observe(_state(100, 160) | change, "noop").any()
    mario = _parts(view.observe(_state(103, 160, mario_hammer=1), "noop"))["mario"]
    assert mario[11] == 0 and mario[14] == pytest.approx(1 / 150)


@pytest.mark.parametrize("change", [{"screen": 1}, {"mario_alive": 0}, {"step": 0x0D}])
def test_the_counts_start_again_after_mario_was_not_in_play(change):
    # A jump, then standing with no progress: the last rivet is to the right.
    here = _state(100, 160, [RIVET_BIT[2, 179]])
    view = RivetView()
    for state in (here, here | {"mario_y": 150, "mario_jumping": 1}, here, here):
        counted = _parts(view.observe(state, "noop"))
    assert counted["waiting"].tolist() == _near([3 / 40, 3 / 200, 0, 2 / 4, 0])
    assert counted["progress"].tolist() == _near([3 / 40, 3 / 200])
    view.observe(here | change, "noop")
    again = _parts(view.observe(here, "noop"))
    assert again["waiting"].tolist() == [0, 0, 0, 1, 0] and not again["progress"].any()


def test_climbing_is_not_standing_still():
    view = RivetView()
    for y in (190, 185, 180):
        waiting = _parts(view.observe(_state(91, y, mario_on_ladder=1), "up"))["waiting"]
    assert waiting[0] == 0
    assert _parts(view.observe(_state(91, 180, mario_on_ladder=1), "up"))["waiting"][0] > 0


def test_a_fireball_below_him_cannot_come_down_and_a_climber_counts_for_its_floor():
    low = _see(_state(100, 160, fires=[(130, 198)], **_fire(way=2, base=200, wait=43)))
    assert low["reach"][0] == 0
    above = _see(_state(100, 200, fires=[(130, 158)], **_fire(way=2, base=160, wait=43)))
    assert above["reach"][0] == 1
    # It climbs from his floor to the next, so it is no longer on his.
    up = _fire(way=8, base=180, wait=3, end=168)
    assert _see(_state(100, 200, fires=[(91, 178)], **up))["reach"][1:3].tolist() == [0.5, 0]


def test_a_held_jump_button_shows_only_on_the_ground():
    air = _see(_state(100, 150, mario_jumping=1), last="jump")["waiting"]
    assert air[2] == 0 and _see(_state(100, 160), last="jump")["waiting"][2] == 1


needs_rom = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)


@needs_rom
@pytest.mark.parametrize("view", ["dkong", "dkong_wide", "dkong_levels"])
def test_the_env_gives_both_views_and_whose_turn_it_is(view):
    both = KillscreenEnv("dkong", obs_mode=f"{view}+rivets")
    barrels = KillscreenEnv("dkong", obs_mode=view)
    try:
        obs, plain = both.reset(seed=4)[0], barrels.reset(seed=4)[0]
        for _ in range(4):
            assert both.observation_space.contains(obs)
            assert np.array_equal(obs[view], plain)
            assert obs["turn"].tolist() == [1] and not obs["rivets"].any()
            obs, plain = both.step(2)[0], barrels.step(2)[0]
        if view == "dkong_wide":
            # After Mario's three jump values comes the action the env held last.
            assert barrels._last_action == 2
            assert plain[dkong_feature_count() + 3 :][:8].tolist() == [0, 0, 1, 0, 0, 0, 0, 0]
        # Only the RAM decides, so the rest can be asked with made-up states.
        turns = {1: _state(100, 160, screen=3), 2: _state(100, 160)}
        turns[0] = _state(100, 160, mario_alive=0)
        for turn, state in turns.items():
            seen = both._see_dkong(state)
            assert seen["turn"].tolist() == [turn]
            assert seen["rivets"].any() == (turn == 2)
        both._last_action = 7
        assert both._see_dkong(turns[2])["rivets"][22] == 1
    finally:
        both.close()
        barrels.close()


@needs_rom
def test_a_later_rivet_net_has_its_turn_from_level_2_and_leaves_the_rest_alone():
    old = KillscreenEnv("dkong", obs_mode="dkong_wide+dkong_levels+elevators+rivets")
    new = KillscreenEnv("dkong", obs_mode="dkong_wide+dkong_levels+elevators+rivets+later_rivets")
    try:
        obs, before = new.reset(seed=4)[0], old.reset(seed=4)[0]
        assert new.observation_space.contains(obs)
        places = [(1, 1), (1, 2), (3, 2), (4, 1), (4, 1), (4, 2), (4, 3)]
        for screen, level in places:
            state = _state(100, 160, [(120, 160)], screen=screen, level=level)
            obs, before = new._see_dkong(state), old._see_dkong(state)
            for name in before.keys() - {"turn"}:
                assert np.array_equal(obs[name], before[name])
            assert np.array_equal(obs["later_rivets"], obs["rivets"])
            later = screen == 4 and level > 1
            assert obs["turn"].tolist() == ([5] if later else before["turn"].tolist())
        gone = _state(100, 160, level=2, mario_alive=0)
        assert new._see_dkong(gone)["turn"].tolist() == [0]
    finally:
        old.close()
        new.close()


@needs_rom
def test_three_nets_share_a_game_by_screen_and_level():
    three = KillscreenEnv("dkong", obs_mode="dkong_wide+dkong_levels+rivets")
    two = KillscreenEnv("dkong", obs_mode="dkong_wide+rivets")
    widest = KillscreenEnv("dkong", obs_mode="dkong_levels")
    envs = (three, two, widest)
    try:
        seen = [env.reset(seed=4)[0] for env in envs]
        for _ in range(4):
            obs, before, levels = seen
            assert three.observation_space.contains(obs)
            assert obs["turn"].tolist() == [1]
            for name in ("dkong_wide", "rivets", "turn"):
                assert np.array_equal(obs[name], before[name])
            assert np.array_equal(obs["dkong_levels"], levels)
            seen = [env.step(2)[0] for env in envs]
        # Screens other than barrels and rivets stay with the first net on every level.
        for screen, level, turn in (
            (1, 1, 1),
            (1, 2, 2),
            (1, 5, 2),
            (3, 2, 1),
            (4, 1, 3),
            (4, 2, 3),
        ):
            state = _state(100, 160, screen=screen, level=level)
            assert three._see_dkong(state)["turn"].tolist() == [turn]
        assert three._see_dkong(_state(100, 160, mario_alive=0))["turn"].tolist() == [0]
        assert two._see_dkong(_state(100, 160, screen=1, level=2))["turn"].tolist() == [1]
    finally:
        for env in envs:
            env.close()


@needs_rom
def test_a_game_starts_from_a_state_another_env_kept(tmp_path):
    first = KillscreenEnv("dkong", obs_mode="rivets", sticky_action_prob=0.0)
    second = KillscreenEnv("dkong", obs_mode="dkong", sticky_action_prob=0.0)
    try:
        first.reset(seed=3)
        for _ in range(10):
            first.step(2)
        first._bridge.save_state("here")
        first._bridge.keep_state("here", tmp_path / "here.sta")
        kept = first.last_state
        assert (tmp_path / "here.sta").stat().st_size > 0
        second._bridge.add_state("there", tmp_path / "here.sta")
        second.reset(seed=8)
        second.step(1)
        second.reset(options={"state": "there", "frames": 1})
        assert second._last_action == 0
        assert abs(second.last_state["mario_x"] - kept["mario_x"]) <= 2
        assert kept["mario_x"] > 63 + 10
        second.reset(options={"state": "there", "frames": 9})
        assert second.last_state["step"] == 0x0C
    finally:
        first.close()
        second.close()


def test_the_view_gives_the_odds_at_the_real_speed_beside_the_slow_ones():
    fires = {"fires": [(174, 160)], "fireball_0_base": 160, "fireball_0_way": 2}
    slow = _see(_state(110, 160, difficulty=1, fireball_0_wait=43, **fires))
    fast = _see(_state(110, 160, difficulty=3, fireball_0_wait=43, **fires))
    assert slow["paced_plans"].tolist() == slow["plans"].tolist()
    assert fast["plans"].tolist() == slow["plans"].tolist()
    stand = PLANS.index("stand") * 3
    assert slow["paced_plans"][stand + 1] == 0
    assert fast["paced_plans"][stand + 1] > 0
    assert fast["paced_ways"][:2].tolist() == _near(
        [fast["paced_plans"][stand + 1], fast["paced_plans"][stand + 2]]
    )
    assert (slow["pace"][0], fast["pace"][0]) == (0, 0.5)


def test_the_view_shows_a_fireball_standing_at_a_ladder_top():
    fires = {"fires": [(110, 160)], "fireball_0_base": 160, "fireball_0_wait": 20}
    stands = _see(_state(90, 160, difficulty=3, fireball_0_frozen=51, **fires))
    assert stands["pace"].tolist() == _near([0.5, 1, 0.2] + [0] * 8)
    walks = _see(_state(90, 160, difficulty=3, fireball_0_frozen=0, **fires))
    stand = PLANS.index("stand") * 3
    assert walks["paced_plans"][stand] > stands["paced_plans"][stand]
    assert stands["plans"].tolist() == walks["plans"].tolist()
