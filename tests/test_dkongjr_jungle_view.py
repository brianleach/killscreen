import os
from pathlib import Path

import numpy as np
import pytest
from test_dkongjr_jungle import _jaw, _state

from killscreen.dkongjr_jungle_route import jungle_reward
from killscreen.dkongjr_jungle_rules import FIELDS, open_worths, rules_way
from killscreen.dkongjr_jungle_view import HELD, PARTS, SEEN, JungleView, jungle_feature_count
from killscreen.dkongjr_rules import MOVES
from killscreen.env import KillscreenEnv

FIXTURE = Path(__file__).parent / "fixtures" / "dkongjr_jungle_view.npz"
AT_TOP = {"junior_faces_right": 0, "bonus_left": 40}


def seen(state, last="noop"):
    """The view's parts by name."""
    values = JungleView().observe(state, last)
    assert values.shape == (jungle_feature_count(),) and values.dtype == np.float32
    parts, start = {}, 0
    for name, width in PARTS:
        parts[name], start = values[start : start + width], start + width
    return parts


def test_nothing_shows_while_junior_cannot_be_moved():
    for change in ({"screen": 3}, {"step": 13}, {"junior_alive": 0}, {"junior_has_key": 1}):
        assert not JungleView().observe(_state(bonus_left=40) | change, "up").any()


def test_the_view_says_where_he_is_and_what_was_held():
    junior = seen(_state(107, 140, junior_on_vine=1, junior_wait=6), "up")["junior"]
    assert junior[:2] == pytest.approx([107 / 255, 92 / 184])
    assert junior[2:8].tolist() == [1, 1, 0, 0, 0, 0.5]
    assert junior[10:].tolist() == [move == "up" for move in HELD]


def test_the_best_move_is_the_one_that_is_none_the_worse():
    state = _state(192, 72, **AT_TOP, **_jaw(155, 72, "release_0"))
    for last in ("left", "jump_left"):
        rows = seen(state, last)["moves"][:-1].reshape(len(MOVES), 3)
        worth = open_worths(state, last)
        assert [move for move, row in zip(MOVES, rows, strict=True) if row[0]] == [
            move for move in MOVES if move in worth
        ]
        assert MOVES[rows[:, 1].argmin()] == rules_way(state, last)
        assert (rows[rows[:, 0] == 0, 1:] == 1).all()


def test_in_the_air_there_is_no_move():
    moves = seen(_state(100, 200, junior_jumping=1))["moves"]
    assert not moves[:-1].reshape(len(MOVES), 3)[:, 0].any() and moves[-1] == 0


def test_the_nearest_snapjaws_come_first():
    jaws = _jaw(100, 232, "snapjaw_0") | _jaw(60, 232, "snapjaw_3") | _jaw(24, 220, "release_9")
    parts = seen(
        _state(**jaws, snapjaw_0_dir=1, snapjaw_3_dir=2, release_1_active=1, snapjaw_1_x=30)
    )
    first, second, *others = parts["red"].reshape(SEEN, -1)
    assert first.tolist() == pytest.approx([1, 36 / 128, 1, 0, 0, 1, 0, 0, 0])
    assert second.tolist() == pytest.approx([1, 76 / 128, 1, 0, 0, 0, 1, 0, 0])
    assert not np.any(others)
    # One of Mario's at x 0 is not out yet, and a red one that is not active is not there.
    assert parts["marios"][:5].tolist() == pytest.approx([1, 0, 0, -12 / 128, -0.5])
    assert not parts["marios"][5:].any()


def test_no_field_of_the_game_s_luck_or_a_clock_goes_into_the_worths():
    parts = {name.rsplit("_", 1)[-1] for name in FIELDS if name.startswith(("snapjaw", "release"))}
    assert parts == {"active", "x", "y", "dir"}
    assert not {name for name in FIELDS if name.startswith("release") and name.endswith("dir")}
    assert set(FIELDS) <= set(_state())


def test_the_values_are_the_same_to_the_last_bit():
    """300 made-up states. Trained nets depend on the values, so a change here means training
    again."""
    saved = np.load(FIXTURE)
    keys, view = saved["keys"].tolist(), JungleView()
    for row, numbers in enumerate(saved["states"].tolist()):
        state = dict(zip(keys, numbers, strict=True))
        now = view.observe(state, HELD[saved["held"][row]])
        assert now.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_the_critic_is_paid_for_the_way_done_the_clear_and_the_life():
    far, near, air = _state(180, 72), _state(170, 72), _state(175, 66, junior_jumping=1)
    reward, over = jungle_reward(far, near)
    assert reward > 0 and not over
    assert jungle_reward(near, far) == (pytest.approx(-reward), False)
    assert jungle_reward(far, air) == jungle_reward(air, near) == (0.0, False)
    assert jungle_reward(near, near | {"junior_alive": 0}) == (-5, True)
    assert jungle_reward(near, near | {"junior_has_key": 1}) == (10, True)
    assert jungle_reward(near, near | {"screen": 3, "step": 8}) == (10, True)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_env_shows_the_view():
    env = KillscreenEnv("dkongjr", obs_mode="jr_jungle", sticky_action_prob=0)
    try:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs) and obs.any()
        obs = env.step(2)[0]
        assert np.array_equal(obs, JungleView().observe(env.last_state, "right"))
    finally:
        env.close()
