import os
from pathlib import Path

import numpy as np
import pytest

from killscreen.dkongjr_electric_route import (
    electric,
    electric_reward,
    frames_left,
    on_electric,
)
from killscreen.dkongjr_electric_rules import (
    BEAMS,
    DROPS,
    REACH,
    _blue_paths,
    _blue_step,
    _rect_step,
    forecast,
    rules_way,
)
from killscreen.dkongjr_electric_view import PARTS, ElectricView, electric_feature_count
from killscreen.dkongjr_jungle_view import HELD
from killscreen.dkongjr_start import ELECTRIC, start_at
from killscreen.dkongjr_views import JR_SCREENS, JrViews
from killscreen.env import KillscreenEnv, resolve_game

FIXTURE = Path(__file__).parent / "fixtures" / "dkongjr_electric_view.npz"
GAME = resolve_game("dkongjr")
VINES = ((107, 24, 48), (211, 48, 135), (235, 48, 135), (19, 88, 175), (43, 88, 175))
VINES += ((211, 144, 216), (235, 144, 216), (19, 184, 232), (43, 184, 232))


def electric_state(x=24, y=240, **fields):
    state = dict.fromkeys(GAME.state_keys(), 0)
    for i, (at, top, bottom) in enumerate(VINES):
        state |= {f"vine_pos_{i}_x": at, f"vine_y0_{i}_y": top, f"vine_y1_{i}_y": bottom}
    state |= {"junior_x": x, "junior_y": y, "junior_alive": 1, "step": 12, "screen": 4}
    state |= {"lives": 3, "level": 3, "difficulty": 5, "bonus_timer": 80, "bonus_left": 70}
    state |= {"junior_faces_right": 1}
    return state | fields


def spark(slot, x, y, way, active=1, blue=0):
    return {
        f"release_{slot}_active": active,
        f"release_{slot}_x": x,
        f"release_{slot}_y": y,
        f"release_{slot}_dir": way,
        f"release_{slot}_blue": blue,
    }


def test_only_the_electric_screen_until_he_has_the_key():
    assert on_electric(electric_state())
    for change in ({"screen": 3}, {"step": 13}, {"junior_alive": 0}, {"junior_has_key": 1}):
        assert not on_electric(electric_state(**change))
        assert not ElectricView().observe(electric_state(**change), "up").any()


def test_the_terrain_leads_to_the_key():
    state = electric_state()
    terrain = electric(state)
    assert terrain.frames_to(terrain.on_vine(0))[terrain.place(state)] > 0
    low, high = electric_state(43, 204, junior_on_vine=1), electric_state(43, 196, junior_on_vine=1)
    assert electric_reward(low, high)[0] > 0 and not electric_reward(low, high)[1]
    assert electric_reward(high, high | {"junior_has_key": 1})[1]
    assert electric_reward(high, high | {"screen": 3}) == (10, True)
    assert electric_reward(high, high | {"junior_alive": 0}) == (-5, True)
    in_air = electric_state(80, 200, junior_jumping=1)
    assert frames_left(in_air) is None
    assert electric_reward(low, in_air) == electric_reward(in_air, low) == (0, False)


def test_a_spark_goes_round_its_beam():
    # Slot 0 moves two pixels a frame and turns at the edges of the top beam.
    assert _rect_step(56, 71, 4, 71, 88, 2) == (54, 71, 32)
    assert _rect_step(54, 87, 32, 71, 88, 2) == (54, 88, 2)
    assert _rect_step(198, 88, 2, 71, 88, 2) == (200, 88, 16)
    assert _rect_step(200, 72, 16, 71, 88, 2) == (200, 71, 4)
    # Slot 1 is slower on level 3 than on later levels.
    assert forecast(electric_state(**spark(1, 97, 127, 2)))[2][0][0, 1] == 101
    assert forecast(electric_state(level=4, **spark(1, 97, 127, 2)))[2][0][0, 1] == 105


def test_a_blue_spark_drops_with_even_odds_at_the_gaps():
    odds = [(o, tr) for o, tr in _blue_paths(180, 88, 4)]
    assert sorted(round(o, 3) for o, _ in odds) == [0.125, 0.125, 0.25, 0.5]
    dropped = []
    for _, tr in odds:
        ys = tr[1]
        xs = tr[0][ys > 88]
        dropped.append(int(xs[0]))
    assert sorted(dropped) == sorted(DROPS)
    # At the last gap it must turn down.
    assert _blue_step(68, 88, 4) == [(1.0, 67, 88, 1)]
    # Through a gap it goes down to the next beam and then turns.
    assert _blue_step(179, 125, 1) == [(1.0, 179, 126, 1)]
    assert _blue_step(179, 126, 1) == [(1.0, 179, 126, 4)]


def test_the_forecast_has_a_track_for_each_blue_way_and_the_rectangles():
    state = electric_state(
        **spark(0, 102, 71, 4),
        **spark(4, 180, 88, 4, blue=1),
        **spark(8, 104, 71, 2, active=1, blue=1),
    )
    odds, reach, tracks = forecast(state)
    assert len(odds) == 1 + 4 + 2
    assert reach.shape == (len(odds), 4, 4) and (reach[0] == REACH).all()
    assert abs(odds.sum() - 3) < 1e-6
    # Slot 0 is on the top edge at x 102 and moves left by 2 a frame.
    assert tracks[0][0, 1] == 94 and tracks[0][1, 1] == 71


def test_the_view_shows_junior_moves_and_sparks():
    def part(name, state, last="noop"):
        values, start = ElectricView().observe(state, last), 0
        for this, width in PARTS:
            if this == name:
                return values[start : start + width].tolist()
            start += width

    state = electric_state(**spark(0, 100, 71, 4), **spark(4, 180, 88, 4, blue=1))
    junior = part("junior", state)
    assert junior[0] == pytest.approx(24 / 255) and junior[2] == 1 and junior[-8 + 0] == 1
    sparks = part("sparks", state)
    assert sparks[0] == 1 and sparks[1] == 0 and sparks[7] == 1 and sparks[11] == 0
    assert sparks[48] == 1 and sparks[48 + 7] == 1 and sparks[48 + 11] == 1


def test_the_values_are_the_same_to_the_last_bit():
    """300 made-up states. Trained nets depend on the values, so a change here means training
    again."""
    saved = np.load(FIXTURE)
    keys, view = saved["keys"].tolist(), ElectricView()
    assert saved["values"].shape == (300, electric_feature_count())
    for row, numbers in enumerate(saved["states"].tolist()):
        state = dict(zip(keys, numbers, strict=True))
        now = view.observe(state, HELD[saved["held"][row]])
        assert now.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_nets_joined_before_keep_their_turns():
    assert list(JR_SCREENS)[:4] == [
        "jr_jungle",
        "jr_chains",
        "jr_springboard",
        "jr_later_chains",
    ]
    assert list(JR_SCREENS)[-1] == "jr_electric"
    joined = "jr_jungle+jr_chains+jr_springboard+jr_later_chains"
    assert JrViews(joined).observe(electric_state(), "noop")["turn"].tolist() == [0]
    both = JrViews(joined + "+jr_electric")
    assert both.observe(electric_state(), "noop")["turn"].tolist() == [5]
    assert both.observe(electric_state(screen=3), "noop")["turn"].tolist() == [0]


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_forecast_and_the_rules_hold_in_the_game():
    env = KillscreenEnv(
        "dkongjr", sticky_action_prob=0, start_delay_max_frames=0, obs_mode="jr_electric"
    )
    try:
        env.reset(seed=660900)
        obs, _ = start_at(env, 3, ELECTRIC)
        state = env.last_state
        assert obs.any() and obs.tobytes() == ElectricView().observe(state, "noop").tobytes()
        odds, _, tracks = forecast(state)
        for slot in (0, 1, 2, 3, 7):
            bx, by, bd = (state[f"release_{slot}_{p}"] for p in ("x", "y", "dir"))
            top, bottom = BEAMS[slot]
            speed = 2 if slot == 0 or (slot == 1 and state["level"] > 3) else 1
            xs, ys = [], []
            for frame in range(161):
                if frame % 4 == 0:
                    xs.append(bx)
                    ys.append(by)
                if frame < 160:
                    bx, by, bd = _rect_step(bx, by, bd, top, bottom, speed)
            assert any(np.array_equal(t, np.array([xs, ys])) for t in tracks)
        action = rules_way(state, "noop")
        assert action in ("noop", "left", "right", "up", "down", "jump_left", "jump_right")
    finally:
        env.close()
