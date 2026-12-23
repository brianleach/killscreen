import os

import numpy as np
import pytest
from test_dkong_rivet_route import _state

from killscreen.dkong_rivet_route import MOVES, RIVET_BIT, frames_left
from killscreen.dkong_rivet_view import PARTS, RivetView, rivet_feature_count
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
    assert rivet_feature_count() == 214
    fires = [(120, 158), (80, 158)]
    for state in (
        _state(100, 160, fires=fires),
        _state(63, 240),
        _state(163, 180, mario_on_ladder=1),
        _state(60, 80, [0]),
    ):
        view = RivetView()
        assert view.observe(state, "noop").shape == (214,)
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


def test_the_view_ends_with_the_plain_walk():
    seen = _see(_state(100, 160, [RIVET_BIT[2, 179]], [(120, 158)]))["plain_walk"]
    assert seen.tolist() == [float(move == "jump_right") for move in MOVES]


@pytest.mark.parametrize(
    "change", [{"screen": 1}, {"mario_alive": 0}, {"step": 0x0D}, {"rivets_left": 0}]
)
def test_the_view_is_empty_and_forgets_while_mario_is_not_in_play(change):
    view = RivetView()
    view.observe(_state(100, 160, mario_hammer=1), "noop")
    assert not view.observe(_state(100, 160) | change, "noop").any()
    mario = _parts(view.observe(_state(103, 160, mario_hammer=1), "noop"))["mario"]
    assert mario[11] == 0 and mario[14] == pytest.approx(1 / 150)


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
