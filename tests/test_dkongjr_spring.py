import os
from pathlib import Path

import numpy as np
import pytest

from killscreen import dkongjr_spring_rules
from killscreen.dkongjr_rules import LOOK, SLICE, TIMES
from killscreen.dkongjr_spring_route import (
    PLATFORM_ENDS,
    ROPE_ENDS,
    ROPE_HIGH,
    ROPE_LOW,
    course,
    frames_left,
    jump_ends,
    on_springboard,
    on_springboard_later,
    on_springboard_level2,
    spring_reward,
    springboard,
    throw_ends,
)
from killscreen.dkongjr_spring_rules import (
    BIRD_REACH,
    EGG_GONE,
    EGG_X,
    TURN_X,
    clear_of_platform,
    forecast,
    lands_on_platform,
    rows_of,
    spawn_threshold,
    spring_way,
)
from killscreen.dkongjr_spring_view import HELD, PARTS, SpringView, spring_feature_count
from killscreen.dkongjr_start import start_at
from killscreen.dkongjr_views import JR_SCREENS, JrViews, joined_modes
from killscreen.env import KillscreenEnv, resolve_game

FIXTURE = Path(__file__).parent / "fixtures" / "dkongjr_spring_view.npz"
GAME = resolve_game("dkongjr")
VINES = ((107, 24, 48), (155, 24, 48), (19, 72, 104), (43, 72, 176), (67, 72, 152), (91, 72, 120))
VINES += ((115, 72, 128), (139, 72, 120), (163, 72, 152), (187, 72, 120), (211, 56, 120))
VINES += ((235, 56, 120), (211, 176, 216), (235, 176, 216), (19, 112, 176))


LOW_ROPE = {"block_3_x": 90, "rope_0_x": 90, "block_3_way": 255}


def spring_state(x=24, y=224, **fields):
    state = dict.fromkeys(GAME.state_keys(), 0)
    for i, (at, top, bottom) in enumerate(VINES):
        state |= {f"vine_pos_{i}_x": at, f"vine_y0_{i}_y": top, f"vine_y1_{i}_y": bottom}
    state |= {"junior_x": x, "junior_y": y, "junior_alive": 1, "step": 12, "screen": 1}
    state |= {"lives": 3, "level": 2, "junior_faces_right": 1, "bonus_timer": 99, "bonus_left": 50}
    state |= {"block_1_x": 104, "block_1_way": 1, "block_3_x": 58, "block_3_way": 1}
    return state | {"rope_0_x": 58, "rope_0_y": ROPE_LOW, "rope_0_phase": 0} | fields


def on_vine(x, y, **fields):
    return spring_state(x, y, junior_on_vine=1, **fields)


def on_rope(x, y, **fields):
    return on_vine(x, y, junior_on_rope=1, **{"rope_0_x": x, "block_3_x": x} | fields)


def on_platform(off, **fields):
    state = spring_state(0, 196, junior_on_platform=1, junior_faces_right=0, **fields)
    return state | {"junior_x": state["block_1_x"] + off}


def bird(slot, x, y):
    return {f"bird_{slot}_active": 1, f"bird_{slot}_x": x, f"bird_{slot}_y": y}


def test_on_the_springboard_until_he_has_the_key():
    assert on_springboard(spring_state())
    for change in ({"screen": 2}, {"step": 13}, {"junior_alive": 0}, {"junior_has_key": 1}):
        assert not on_springboard(spring_state(**change))
        assert not SpringView().observe(spring_state(**change), "up").any()


def test_the_platform_and_the_ropes_go_there_and_back():
    ahead = course(spring_state(block_1_x=126, block_1_tick=2), 600)
    assert ahead.platform[:12] == [126, 126, 127, 127, 127, 127, 128, 128, 128, 128, 127, 127]
    assert ahead.platform[256:] == ahead.platform[:344]
    assert (min(ahead.platform), max(ahead.platform)) == PLATFORM_ENDS
    assert (min(ahead.rope), max(ahead.rope)) == ROPE_ENDS
    assert ahead.second_rope(0) == ahead.rope[0] + 48
    # On arrival the ropes start to the left of that.
    assert course(spring_state(block_3_x=54), 21).rope[::4] == [54, 55, 56, 57, 58, 59]
    back = course(spring_state(block_1_x=126, block_1_way=255), 9)
    assert back.platform == [126] * 4 + [125] * 4 + [124]


def test_the_first_rope_goes_up_in_one_phase_and_down_in_another():
    ys = course(spring_state(rope_0_count=62), 260).rope_y
    # The count runs over after two frames; there and every 8 frames on it goes up a pixel.
    assert ys[:3] == [170, 170, 169] and ys[10] == 168
    assert min(ys) == ROPE_HIGH and ys[129] == ROPE_HIGH and ys[130] == ROPE_HIGH + 1
    assert ys[170] == ROPE_LOW


def test_what_the_springboard_throws_him_to():
    ahead = course(spring_state(), 540)
    ends = {begins: throw_ends(45, ahead, begins) for begins in range(0, 400, 4)}
    assert set(ends.values()) == {"rope", "platform", None}
    lands = 45 + 26 + 53 // 2
    for begins, end in ends.items():
        if end == "platform":
            assert abs(lands - ahead.platform[begins + 121]) < 12


def test_a_jump_from_the_platform_needs_the_rope_low():
    low = on_platform(0, **LOW_ROPE)
    x = low["junior_x"]
    assert jump_ends(x, course(low, 60), 0) == "rope"
    assert jump_ends(x, course(low | {"rope_0_y": ROPE_HIGH}, 60), 0) != "rope"
    under = on_platform(0, block_1_x=118, block_1_way=255)
    assert jump_ends(118, course(under, 60), 0) is None  # it catches the second rope on the way up


def test_the_reward_pays_the_way_the_key_and_the_life():
    low, high = on_vine(43, 170), on_vine(43, 150)
    assert spring_reward(low, high)[0] == -spring_reward(high, low)[0] > 0
    assert spring_reward(low, high)[1] is False
    assert spring_reward(high, high | {"junior_has_key": 1}) == (10, True)
    assert spring_reward(high, high | {"screen": 3, "step": 10}) == (10, True)
    assert spring_reward(high, high | {"junior_alive": 0}) == (-5, True)
    in_air = spring_state(80, 200, junior_jumping=1)
    assert frames_left(in_air) is None and spring_reward(low, in_air) == (0, False)
    way = [spring_state(90), spring_state(24), on_rope(110, 182, rope_0_x=62), on_platform(0)]
    way += [on_rope(80, 182), low, high, on_vine(235, 100), spring_state(150, 64)]
    left = [frames_left(state) for state in way]
    assert left == sorted(left, reverse=True) and len(set(left)) == len(left)


def test_the_row_a_bird_turns_into():
    assert rows_of(0, 80, 100) == [(0.5, 88), (0.5, 104)]
    assert rows_of(0, 89, 100) == [(1, 104)]
    assert rows_of(3, 80, 100) == [(1, 99)] and rows_of(3, 80, 86) == [(1, 88)]
    assert rows_of(3, 80, 60) == [(1, 120)] == rows_of(3, 110, 180)
    assert rows_of(3, 110, 100) == [(1, 110)]
    assert rows_of(2, 115, 100) == [(1, 120)]


def _at(track, frame):
    return track[:, frame // SLICE].tolist()


def test_birds_fly_over_down_and_back():
    odds, reach, tracks = forecast(spring_state(43, 170, **bird(2, 154, 66)))
    assert odds[0] == 1 and (reach[0] == BIRD_REACH).all()
    assert _at(tracks[0], 0) == [154, 66] and _at(tracks[0], 20) == [TURN_X, 66]
    assert _at(tracks[0], 40) == [TURN_X, 86] and _at(tracks[0], 80) == [160, 112]
    _, _, (level, *_) = forecast(spring_state(43, 170, **bird(2, 47, 112)))
    assert _at(level, 40) == [7, 112] and _at(level, 44) == [0, 0]  # gone


def test_the_next_bird_comes_with_the_bonus_and_takes_the_first_free_slot():
    odds, _, tracks = forecast(spring_state(bonus_timer=20))
    assert len(odds) == 4  # slot 0 or 1 for the first two: each has two rows
    assert _at(tracks[0], 16) == [0, 0] and _at(tracks[0], 20) == [76, 66]
    taken = forecast(spring_state(bonus_timer=20, **bird(0, 100, 66)))
    assert len(taken[0]) == 6 and tracks.shape[2] == TIMES
    late = forecast(spring_state(bonus_timer=LOOK + 1))
    assert len(late[0]) == 0 and late[1].shape == (0, 4, 4) and late[2].shape == (0, 2, TIMES)


def test_birds_1_and_3_let_go_of_an_egg_unless_he_is_on_top():
    eggs = [
        (tracks[:, 0] == EGG_X).any(1).sum()
        for state in (
            spring_state(43, 170, **bird(1, TURN_X, 100)),
            spring_state(43, 64, **bird(1, TURN_X, 100)),
            spring_state(43, 170, **bird(2, TURN_X, 100)),
            spring_state(43, 170, bird_3_egg=1, bird_3_egg_y=EGG_GONE + 1),
        )
        for tracks in [forecast(state)[2]]
    ]
    assert eggs == [1, 0, 0, 1]


def test_the_seeker_leaves_him_no_time_just_after_it_turns():
    alone = {"bonus_timer": LOOK}
    seeker = forecast(on_vine(163, 105, **alone, **bird(3, TURN_X, 90)))
    assert len(seeker[0]) == 3  # the bird, its row while it is close, the egg
    assert seeker[1][1, 0, 2] > 32 and _at(seeker[2][1], 20)[1] == 104
    assert _at(seeker[2][1], 60) == [0, 0]
    assert len(forecast(on_vine(163, 180, **alone, **bird(3, TURN_X, 90)))[0]) == 2
    assert len(forecast(on_vine(163, 105, **alone, **bird(3, 120, 104)))[0]) == 1


def test_he_stops_and_faces_the_springboard_before_he_jumps():
    assert spring_way(spring_state(24), "noop") == "right"
    assert spring_way(spring_state(50), "noop") == "left"
    assert spring_way(spring_state(46, junior_faces_right=0), "noop") == "left"
    assert spring_way(spring_state(41, junior_faces_right=0), "noop") == "right"
    moves = {way: spring_way(spring_state(42, block_1_x=way), "noop") for way in range(96, 128, 2)}
    assert set(moves.values()) == {"jump_right", "noop"}
    good = next(way for way, move in moves.items() if move == "jump_right")
    assert spring_way(spring_state(42, block_1_x=good), "right") == "noop"


def test_from_the_pillar_he_jumps_back_past_the_platform():
    clear = {"block_1_x": 128}
    assert spring_way(spring_state(110, **clear), "noop") == "left"
    assert spring_way(spring_state(88, **clear), "noop") == "right"
    assert spring_way(spring_state(94, **clear), "noop") == "left"
    left = spring_state(90, junior_faces_right=0)
    assert spring_way(left | {"junior_x": 84}, "noop") == "right"
    assert spring_way(left | clear, "noop") == "jump_left"
    assert spring_way(left | clear, "left") == "noop"
    under = left | {"block_1_x": 96}
    assert not clear_of_platform(90, course(under, 60)) and spring_way(under, "noop") == "noop"


def test_on_the_springboard_he_presses_the_button_anew():
    down = spring_state(70, 236, junior_on_spring=1, junior_jumping=1)
    assert spring_way(down, "noop") == "jump"
    assert spring_way(down, "jump") == spring_way(down, "jump_right") == "noop"
    assert spring_way(spring_state(80, 200, junior_jumping=1), "noop") == "noop"
    assert spring_way(spring_state(24, junior_landing=1), "noop") == "noop"
    assert spring_way(spring_state(24, junior_jumping=1), "noop") == "noop"
    assert spring_way(spring_state(200), "noop") == "noop"  # no way leads on from there


def test_on_the_platform_he_waits_for_the_rope_and_faces_it():
    assert spring_way(on_platform(0, **LOW_ROPE), "noop") == "jump_left"
    assert spring_way(on_platform(0, **LOW_ROPE), "left") != "jump_left"
    assert spring_way(on_platform(0, **LOW_ROPE) | {"junior_faces_right": 1}, "noop") == "left"
    assert spring_way(on_platform(9), "noop") == "left"
    assert spring_way(on_platform(-9), "noop") == "right"


def test_on_the_platform_he_stands_still_while_no_jump_is_in_sight(monkeypatch):
    monkeypatch.setattr(dkongjr_spring_rules, "spot_to_wait", lambda off, ahead: None)
    assert spring_way(on_platform(5), "noop") == "noop"


def test_on_the_ropes_he_climbs_rides_and_lets_go():
    assert spring_way(on_rope(90, 182), "noop") == "up"
    assert spring_way(on_rope(90, 174), "noop") == "noop"
    assert spring_way(on_rope(64, 174, block_3_way=255), "noop") == "left"
    second = on_rope(118, 186, rope_0_x=70, block_3_x=70)
    moves = {}
    for x in range(96, 129, 4):
        state = second | {"block_1_x": x}
        moves[x] = spring_way(state, "noop")
        assert (moves[x] == "down") == lands_on_platform(118, 186, course(state, 60))
    assert set(moves.values()) == {"down", "noop"}


def test_the_vines_lead_to_the_key():
    assert spring_way(on_vine(43, 170), "noop") == "up"
    assert spring_way(on_vine(91, 98), "noop") == "right"
    # The row of the bird that comes is his: he does not stay.
    calm, met = on_vine(115, 104), on_vine(115, 104, **bird(0, 150, 104))
    assert spring_way(calm, "noop") == "right" != spring_way(met, "noop")
    assert spring_way(spring_state(116, 64, junior_faces_right=0), "noop") == "jump_left"


def test_the_view_shows_what_carries_him():
    def part(name, state, last="noop"):
        values, start = SpringView().observe(state, last), 0
        for this, width in PARTS:
            if this == name:
                return values[start : start + width].tolist()
            start += width

    floors = part("floors", spring_state(42))
    assert floors[:2] == [1, 0] and floors[2] == 0.25 and not part("floors", on_vine(43, 170))[0]
    assert part("floors", spring_state(90))[:2] == [0, 1]
    assert not any(part("floors", spring_state(42, junior_jumping=1)))
    assert part("platform", on_platform(0, **LOW_ROPE))[2] == 1
    assert not any(part("platform", spring_state(42)))
    assert part("ropes", on_rope(64, 174, block_3_way=255))[:3] == [1, 0, 1]
    birds = part("birds", on_vine(115, 104, **bird(0, 150, 104), **bird(1, 174, 70)))
    assert birds[0] == birds[8] == 1 and birds[5:8] == [0, 0, 1] and birds[13:16] == [0, 1, 0]
    assert part("eggs", on_vine(187, 104, bird_3_egg=1, bird_3_egg_y=104))[5] == 1


def test_the_later_springboard_has_its_own_rules():
    assert (spawn_threshold(2), spawn_threshold(4), spawn_threshold(5)) == (54, 44, 39)
    late = spring_state(level=4)
    assert on_springboard_level2(spring_state()) and not on_springboard_later(spring_state())
    assert on_springboard_later(late) and not on_springboard_level2(late)
    terrain = springboard(late)
    assert terrain.fall_body == 2 and terrain.spans[1] == (30, 51)
    # The shorter rope is taken by swinging to its left side, then waiting for reach.
    center = on_rope(74, 176, level=4, rope_0_x=74, block_3_x=74)
    left = on_rope(62, 176, level=4, rope_0_x=74, block_3_x=74)
    reach = on_rope(59, 176, level=4, rope_0_x=70, block_3_x=70)
    assert spring_way(center, "noop") == "left"
    assert spring_way(left, "noop") == "noop"
    assert spring_way(reach, "noop") == "left"
    # The start floor from level 4 on walks to 47 and lets the next step carry him to 48.
    assert spring_way(spring_state(44, 224, level=4), "noop") == "right"
    assert spring_way(spring_state(46, 224, level=4), "right") == "noop"
    assert spring_way(spring_state(47, 224, level=4), "right") == "noop"
    assert spring_way(spring_state(50, 224, level=4), "right") == "left"


def test_a_later_bird_comes_when_the_counter_and_timer_allow():
    state = spring_state(level=4, bonus_timer=59, bird_spawn_counter=50, bird_spawn_flag=1)
    _, _, tracks = forecast(state)
    # A set flag fills slot 0 on the next frame, and the counter is already over 44.
    assert any(
        abs(tracks[k, 0, 1] - 79) < 1 and abs(tracks[k, 1, 1] - 66) < 1 for k in range(len(tracks))
    )
    # With the counter below 44 the flag is spent without a bird; the next wrap fills slot 0.
    slow = state | {"bird_spawn_counter": 10}
    _, _, tracks = forecast(slow)
    assert not any(
        abs(tracks[k, 0, 1] - 79) < 1 and abs(tracks[k, 1, 1] - 66) < 1 for k in range(len(tracks))
    )
    assert any(
        abs(tracks[k, 0, 15] - 76) < 1 and abs(tracks[k, 1, 15] - 66) < 1
        for k in range(len(tracks))
    )


def test_the_values_are_the_same_to_the_last_bit():
    """300 made-up states. Trained nets depend on the values, so a change here means training
    again."""
    saved = np.load(FIXTURE)
    keys, view = saved["keys"].tolist(), SpringView()
    assert saved["values"].shape == (300, spring_feature_count())
    for row, numbers in enumerate(saved["states"].tolist()):
        state = dict(zip(keys, numbers, strict=True))
        now = view.observe(state, HELD[saved["held"][row]])
        assert now.tobytes() == saved["values"][row].tobytes(), f"row {row}"


def test_nets_joined_before_keep_their_turns():
    assert list(JR_SCREENS)[:3] == ["jr_jungle", "jr_chains", "jr_springboard"]
    three = "jr_jungle+jr_chains+jr_springboard"
    assert {"jr_jungle+jr_chains", three} <= set(joined_modes(list(JR_SCREENS)))
    assert JrViews(three).observe(spring_state(), "noop")["turn"].tolist() == [3]
    assert JrViews("jr_jungle+jr_chains").observe(spring_state(), "noop")["turn"].tolist() == [0]


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_the_courses_and_the_way_to_the_first_vine_hold_in_the_game():
    env = KillscreenEnv(
        "dkongjr", sticky_action_prob=0, start_delay_max_frames=0, obs_mode="jr_springboard"
    )
    try:
        env.reset(seed=640900)
        obs, _ = start_at(env, 2, 1)
        first, seen = env.last_state, []
        ahead = course(first, 1600)
        assert obs.any() and obs.tobytes() == SpringView().observe(first, "noop").tobytes()
        while not (env.last_state["junior_on_vine"] and env.last_state["junior_y"] < 160):
            state = env.last_state
            seen.append((state["block_1_x"], state["rope_0_x"]))
            action = spring_way(state, GAME.action_names()[env._last_action])
            assert len(seen) < 400
            env.step(GAME.action_names().index(action))
        steps = range(len(seen))
        assert seen == [(ahead.platform[4 * i], ahead.rope[4 * i]) for i in steps]
        assert env.last_state["lives"] == first["lives"]
    finally:
        env.close()
