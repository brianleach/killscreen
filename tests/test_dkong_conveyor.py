import os
from types import SimpleNamespace

import numpy as np
import pytest

from killscreen import dkong_conveyor_planner as conveyor_planner
from killscreen.dkong_conveyor_forecast import (
    PLAN_NAMES,
    TIMES,
    FireWatch,
    Forecast,
    Rules,
    fire_paths,
    follow,
    forecast,
    pie_paths,
    pies,
    rule_move,
    worth,
)
from killscreen.dkong_conveyor_planner import FIELDS, RULES, ConveyorPlanner, plan_move, walk
from killscreen.dkong_conveyor_route import (
    CLEARED_STEP,
    CONVEYOR_SCREEN,
    PIES,
    Way,
    conveyor_reward,
    frames_left,
    guard,
    lower_belt,
    on_conveyors,
    way_on,
)
from killscreen.dkong_conveyor_view import PARTS, ConveyorView, conveyor_feature_count
from killscreen.dkong_elevator_planner import PASS, WALK
from killscreen.dkong_rivet_forecast import DOWN, LEFT, LEFT_SLOW, RIGHT, UP
from killscreen.dkong_route import DYING, PLAYING
from killscreen.dkong_start import start_at
from killscreen.env import KillscreenEnv, resolve_game

GAME = resolve_game("dkong")
NAMES = [action.name for action in GAME.actions]
needs_rom = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)


def _state(x, y, fires=(), pie_at=(), **fields):
    """The lower belt runs right for another 400 frames and both side ladders are up."""
    state = dict.fromkeys(GAME.state_keys(), 0)
    state |= {"mario_alive": 1, "step": PLAYING, "lives": 3, "level": 3, "screen": 2}
    state |= {"mario_x": x, "mario_y": y, "bonus_left": 60, "difficulty": 3}
    state |= {"belt_way": 1, "belt_count": 200}
    for slot in range(2):
        state |= {f"side_ladder_{slot}_count": 120, f"side_ladder_{slot}_y": 104}
    for i, (fire_x, fire_y) in enumerate(fires):
        state |= {f"fireball_{i}_status": 1, f"fireball_{i}_x": fire_x, f"fireball_{i}_y": fire_y}
    for (on, pie_x, pie_y), (at_x, at_y) in zip(PIES, pie_at, strict=False):
        state |= {on: 1, pie_x: at_x, pie_y: at_y}
    return state | fields


def _ladder(slot, phase, count, y):
    return {f"side_ladder_{slot}_{k}": v for k, v in (("phase", phase), ("count", count), ("y", y))}


# -- the way ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "live"), [({}, True), ({"screen": 1}, False), ({"mario_alive": 0}, False)]
)
def test_the_screen_is_in_play_only_while_mario_can_be_moved(change, live):
    assert on_conveyors(_state(60, 240) | change) == live


def test_the_way_gets_shorter_from_floor_to_floor():
    way = [(60, 240), (83, 200), (83, 160), (43, 160), (43, 120), (35, 100), (35, 80)]
    left = [frames_left(_state(x, y, mario_on_ladder=int(y == 100))) for x, y in way]
    assert left == sorted(left, reverse=True) and left[-1] == 0
    assert frames_left(_state(130, 246)) == 1500  # nothing under him


def test_mario_takes_the_nearer_gap_though_he_has_to_wait_either_way():
    down = _ladder(0, 2, 0, 120) | _ladder(1, 2, 0, 120)
    assert way_on(_state(80, 160) | down, False) == "jump_left"
    assert way_on(_state(165, 160) | down, False) == "jump_right"
    assert way_on(_state(165, 160, mario_jumping=1) | down, False) == "noop"


def test_the_lower_belt_decides_which_ladder_is_nearer():
    here = _state(123, 200)
    assert way_on(here, False) == "right"
    assert way_on(here | {"belt_way": 255}, False) == "left"
    assert way_on(here, True) == "left"
    turned = Way(here | {"belt_count": 10})
    assert (turned.belt(19), turned.belt(20)) == (1, -1)


@pytest.mark.parametrize(
    ("ladder", "wait"),
    [
        ((0, 120, 104), 0),
        ((0, 20, 104), 40 + 122 + 46 + 68),  # sinks before he is up
        ((1, 0, 112), 61 + 46 + 68),
        ((2, 0, 120), 46 + 68),
        ((3, 0, 112), 34),
    ],
)
def test_the_wait_for_a_side_ladder(ladder, wait):
    assert Way(_state(35, 120) | _ladder(0, *ladder)).wait(0, 0) == wait


@pytest.mark.parametrize(
    ("x", "move", "last", "kept"),
    [
        (68, "left", "noop", "left"),
        (80, "left", "noop", "noop"),
        (168, "right", "noop", "noop"),
        (100, "jump", "jump_left", "noop"),
        (100, "jump", "left", "jump"),
    ],
)
def test_the_guard_keeps_mario_off_the_gaps_and_lets_go_of_the_button(x, move, last, kept):
    assert guard(move, _state(x, 160), last) == kept


def test_only_a_clear_and_a_lost_life_are_paid():
    here = _state(35, 84, mario_on_ladder=1)
    assert conveyor_reward(here, here | {"mario_y": 82}) == (0, False)
    assert conveyor_reward(here, here | {"step": CLEARED_STEP}) == (10, True)
    assert conveyor_reward(here, here | {"screen": 1}) == (10, True)
    assert conveyor_reward(here, here | {"step": DYING}) == (-5, True)


# -- the forecast ----------------------------------------------------------


def _plan(ahead, name):
    at = PLAN_NAMES.index(name)
    return ahead.soon[at], ahead.late[at]


def test_a_pie_kills_from_further_off_than_a_fireball():
    x, y, _, _ = follow(_state(60, 240), "wait_20")
    assert x[:40].tolist() == [60] * 40
    pie = forecast(_state(60, 200, pie_at=[(45, 204)]), [])
    assert _plan(pie, "wait_20")[0] == 0  # both ride the belt, 15 px apart
    assert _plan(forecast(_state(60, 200, pie_at=[(48, 204)]), []), "wait_20")[0] == 1


def test_a_move_that_may_come_a_step_late_is_counted_with_its_odds():
    ahead = forecast(_state(110, 200, pie_at=[(96, 204)]), [])
    assert _plan(ahead, "wait_2")[0] == pytest.approx(0.3)


def test_a_fireball_that_comes_at_him_counts_against_every_plan_that_meets_it():
    watch = FireWatch()
    for at in (84, 81, 78):
        here = _state(60, 240, fires=[(at, 240)])
        fires = watch.observe(here)
    ahead = forecast(here, fires)
    assert _plan(ahead, "way") == (0.5, 0.5)
    assert _plan(forecast(here, []), "way") == (0, 0)
    # Walking on and jumping it is the best of them, though the way up alone is shorter.
    assert PLAN_NAMES[int(worth(ahead).argmax())] == "way_3_jump"
    assert ahead.cost.argmin() == 0


def test_a_plan_that_walks_off_a_floor_is_lost():
    assert _plan(forecast(_state(80, 160), []), "left_3") == (0, 1)


def _ahead(way_cost, other_cost, soon=0.0):
    count = len(PLAN_NAMES)
    cost = np.array([way_cost] + [other_cost] * (count - 1), dtype=float)
    odds = np.array([soon] + [0.0] * (count - 1))
    return Forecast(odds, odds, np.zeros(count), cost, ["right"] + ["jump_left"] * (count - 1))


def test_the_rules_leave_the_way_up_only_for_a_plan_that_is_clearly_better():
    here = _state(110, 200)
    assert rule_move(here, _ahead(100, 90), "noop") == "right"
    assert rule_move(here, _ahead(100, 80), "noop") == "jump_left"
    assert rule_move(here, _ahead(100, 150, soon=0.02), "noop") == "right"
    assert rule_move(here, _ahead(100, 150, soon=0.1), "noop") == "jump_left"
    # The pick goes through the guard, and nothing is picked in the air.
    assert rule_move(here, _ahead(100, 50), "jump_left") == "noop"
    assert rule_move(here | {"mario_jumping": 1}, _ahead(100, 50), "noop") == "noop"


def test_pies_that_do_not_show_yet_are_left_out():
    shown = pies(_state(60, 240, pie_at=[(8, 204), (9, 204), (245, 124), (246, 124)]))
    assert shown == [(9, 204), (245, 124)]


def test_pies_turn_with_the_lower_belt_and_burn_in_the_middle():
    x, _ = pie_paths(_state(60, 240, pie_at=[(100, 204), (118, 124)], belt_count=10))
    assert x[0][TIMES == 20] == 110 and x[0][TIMES == 40] == 100
    assert x[1][TIMES == 10] == 123 and x[1][TIMES == 40] < 0


def _ways(*places):
    watch = FireWatch()
    for x, y in places:
        fires = watch.observe(_state(60, 240, fires=[(x, y)]))
    return dict(fires[0].ways)


def test_a_fireballs_way_is_told_from_how_it_moved():
    assert len(_ways((100, 80))) == 3
    assert _ways((100, 80), (103, 80)) == {RIGHT: 1}
    assert _ways((100, 80), (97, 80), (94, 80), (91, 80)) == {LEFT: 1}
    assert _ways((100, 80), (99, 80), (97, 80), (96, 80)) == {LEFT_SLOW: 1}
    assert _ways((99, 150), (99, 149)) == {UP: 1}
    assert _ways((99, 130), (99, 133)) == {DOWN: 1}
    assert len(_ways((30, 80), (200, 120))) == 3  # another one in the same slot


def test_the_forecast_does_not_use_the_turn_the_game_has_picked():
    seen = [
        forecast(state, FireWatch().observe(state)).late
        for wait in (1, 40)
        for state in [
            _state(60, 240, fires=[(100, 240)], fireball_0_wait=wait, fireball_0_way=wait)
        ]
    ]
    assert np.array_equal(*seen)


@pytest.mark.parametrize(("mario_y", "comes_down"), [(80, False), (200, True)])
def test_fireballs_come_down_only_to_a_mario_below(mario_y, comes_down):
    odds, _, y = fire_paths(90, 120, RIGHT, 0.75, mario_y)
    assert odds.sum() == pytest.approx(1)
    assert (odds[(y > 150).any(axis=1)].sum() > 0.1) == comes_down


def test_the_way_up_ends_on_the_top_belt_unless_the_side_ladder_is_down():
    climbing = _state(35, 108, mario_on_ladder=1)
    ahead = forecast(climbing, [])
    assert ahead.cost[0] == 0
    down = forecast(climbing | _ladder(0, 2, 0, 120), [])
    assert down.cost[0] > 0 and ahead.moves[0] == "up"


def test_the_rules_do_not_walk_into_a_pie_and_forget():
    rules = Rules()
    assert rules.choose(_state(110, 200), "noop") == "right"
    assert rules.choose(_state(110, 200, pie_at=[(128, 204)]), "noop") == "jump_left"
    assert rules.choose(_state(110, 190, mario_jumping=1, mario_jump_frames=10), "noop") == "noop"
    rules.choose(_state(60, 240, fires=[(100, 80)]), "noop")
    rules.forget()
    assert not rules.watch.seen


# -- the planner -----------------------------------------------------------


def test_a_plan_jumps_a_pie_that_comes_at_him_and_not_one_that_leaves():
    came, now = (_state(110, 200, pie_at=[(at, 204)]) for at in (128, 130))
    assert walk(came, now, PASS, False) == "jump_right"
    assert walk(now, came, PASS, False) != "jump_right"


@pytest.mark.parametrize(
    ("style", "move"),
    [
        (("jump", 26), "jump_right"),
        (("wait", 30), "noop"),
        (("flee", 36), "left"),
        (("on", 0), "right"),
    ],
)
def test_a_plan_treats_a_fireball_ahead_in_its_own_way(style, move):
    before, fire = (_state(130, 200, fires=[(at, 200)]) for at in (153, 150))
    assert walk(fire, before, style, False) == move


def test_a_plan_backs_down_from_a_fireball_above_on_the_ladder():
    here = _state(83, 180, fires=[(83, 162)], mario_on_ladder=1)
    assert walk(here, None, PASS, False) == "down"
    assert walk(here, None, ("on", 0), False) == "up"


def test_set_moves_go_through_the_guard():
    plan = (PASS, 0, [])
    assert plan_move("jump_on", plan, _state(80, 160), None, "noop") == "jump_left"
    assert plan_move("jump_on", plan, _state(80, 160), None, "jump") == "noop"
    assert plan_move(WALK, plan, _state(165, 160), None, "noop") == "jump_right"


def test_the_plain_way_plays_by_the_rules_on_the_trys_own_fireballs(monkeypatch):
    earlier, *states = (_state(60, 240, fires=[(at, 240)]) for at in (123, 120, 117, 114, 111))
    held, script = [], iter(states[1:])

    def step(action, *args, **kw):
        held.append(action)
        if len(held) == 1:  # only sets the input for the load
            return None, None, None
        state = next(script)
        return [state[key] for key in FIELDS], None, None

    bridge = SimpleNamespace(step=step, load_state=lambda name: None)
    env = SimpleNamespace(
        game=GAME, last_state=states[0], frame_skip=4, sticky_action_prob=0.0, _bridge=bridge
    )
    planner = ConveyorPlanner(env, seed=0)
    planner.watch.observe(earlier)
    planner.fires, live = planner.watch.observe(states[0]), planner.watch.seen
    planner.see = seen = lambda state: planner.fires
    assert planner.way == (RULES, 0)
    looks = []

    def look(state, fires):
        looks.append(fires)
        return forecast(state, fires)

    monkeypatch.setattr(conveyor_planner, "forecast", look)
    planner._play((RULES, 0, []), "noop", states[0], 3)
    rules, last = Rules(), "noop"
    rules.watch.observe(earlier)
    for state, action in zip(states, held[1:], strict=False):
        last = rules.choose(state, last)
        assert action == GAME.action_input_string(last)
    # The try starts from what the live game had seen, and leaves that track as it was.
    assert looks[0] == planner.fires and len(looks[0][0].ways) == 2
    assert planner.see is seen and live == {0: [(123, 240), (120, 240)]}


@needs_rom
def test_planning_leaves_the_live_game_where_an_unplanned_one_would_be():
    planned = KillscreenEnv("dkong")
    plain = KillscreenEnv("dkong", sticky_action_prob=0.0)
    try:
        for env in (planned, plain):
            env.reset(seed=1)
            start_at(env, 3, CONVEYOR_SCREEN)
        plain.step(planned._last_action)
        planned.step(planned._last_action)
        planner, plans = ConveyorPlanner(planned, seed=1, plans=1, sees_luck=False), 0
        for _ in range(16):
            held = planned.game.actions[planned._last_action].name
            wanted = planner.choose(planned._last_action)
            if planner.scores:
                # The save and the last load leave the game one frame on.
                plain._bridge.step(GAME.action_input_string(held), 1, pixels=False)
                plans += 1
            planned.step(wanted)
            plain.step(planned._last_action)
            assert planned.last_state == plain.last_state
        assert plans > 1
        with pytest.raises(ValueError, match="only knows its own screen"):
            planned._prev_state = planned.last_state | {"screen": 1}
            planner.choose(0)
    finally:
        planned.close()
        plain.close()


# -- the view --------------------------------------------------------------


def _see(*states, last="noop"):
    view = ConveyorView()
    for state in states:
        seen = view.observe(state, last)
    ends = np.cumsum([width for _, width in PARTS])
    return dict(zip((name for name, _ in PARTS), np.split(seen, ends[:-1]), strict=True))


def test_each_part_is_as_wide_as_it_says():
    assert conveyor_feature_count() == 342
    many = {
        "fires": [(x, 80) for x in range(40, 90, 10)],
        "pie_at": [(x, 204) for x in range(20, 80, 10)],
    }
    for state in (_state(100, 200, **many), _state(83, 180, mario_on_ladder=1), _state(60, 240)):
        view = ConveyorView()
        assert view.observe(state, "noop").shape == (342,)
        for name, width in PARTS:
            assert len(getattr(view, f"_{name}")()) == width


def test_the_view_shows_pies_and_leaves_out_new_ones():
    seen = _see(
        _state(100, 200, pie_at=[(7, 204), (118, 204)]),
        _state(100, 200, pie_at=[(8, 204), (116, 204)]),
    )
    assert seen["pies"][:4].tolist() == pytest.approx([1, 116 / 255, 16 / 120, 16 / 40])
    assert seen["pies"][7:12].tolist() == pytest.approx([-0.5, 1, 1, 0, 0])
    assert not seen["pies"][12:].any()


def test_the_view_shows_the_belts_and_side_ladders():
    seen = _see(_state(60, 120) | _ladder(1, 3, 0, 112))["belts"]
    assert seen[:4].tolist() == pytest.approx([1, 200 / 255, 0, 1])
    assert seen[4:8].tolist() == [1, 0, 0, 0] and seen[14:18].tolist() == [0, 0, 0, 1]
    assert seen[20] == pytest.approx(34 / 300)


@pytest.mark.parametrize("change", [{"screen": 4}, {"mario_alive": 0}, {"step": DYING}])
def test_the_view_is_empty_and_forgets_while_mario_is_not_in_play(change):
    view = ConveyorView()
    view.observe(_state(60, 240, fires=[(100, 80)]), "noop")
    assert not view.observe(_state(60, 240) | change, "noop").any()
    after = _state(60, 240, fires=[(103, 80)])
    assert np.array_equal(view.observe(after, "noop"), ConveyorView().observe(after, "noop"))


@needs_rom
def test_a_fifth_net_has_its_turn_and_sees_what_the_saved_states_show():
    joined = KillscreenEnv("dkong", obs_mode="dkong_wide+conveyors+elevators+rivets")
    try:
        obs, _ = joined.reset(seed=1)
        assert joined.observation_space.contains(obs) and obs["turn"].tolist() == [1]
        obs, _ = start_at(joined, 3, CONVEYOR_SCREEN, lives=2)
        # With nothing held a fireball or pie takes a life sooner or later.
        view, lives = ConveyorView(), set()
        view.observe(joined.last_state, NAMES[joined._last_action])
        for _ in range(2500):
            obs, _, over, _, _ = joined.step(0)
            state = joined.last_state
            lives.add(state["lives"])
            assert np.array_equal(obs["conveyors"], view.observe(state, "noop"))
            assert obs["turn"].tolist() == [2.0 if on_conveyors(state) else 0.0]
            if over or len(lives) == 2 and on_conveyors(state):
                break
        assert len(lives) == 2
    finally:
        joined.close()


@needs_rom
def test_belts_pies_and_side_ladders_go_where_they_are_predicted():
    env = KillscreenEnv("dkong", sticky_action_prob=0, start_delay_max_frames=0)
    try:
        env.reset(seed=0)
        start_at(env, 3, CONVEYOR_SCREEN)
        states = [env.last_state]
        while len(states) < 145 and on_conveyors(states[-1]):
            env.step(0)
            states.append(env.last_state)
    finally:
        env.close()
    assert len(states) == 145  # nothing got Mario where he stood
    seen = turned = 0
    for before, after in zip(states[:-10], states[10:], strict=True):
        way = Way(before)
        assert way.belt(40) == lower_belt(after)
        turned += lower_belt(before) != lower_belt(after)
        shown = [slot for slot in PIES if before[slot[0]] and 9 <= before[slot[1]] <= 245]
        for (on, x, y), path in zip(shown, pie_paths(before)[0], strict=True):
            if before[y] == 204 and after[on] and 5 < path[TIMES == 40] < 250:
                assert abs(after[x] - path[TIMES == 40]) <= 1
                seen += 1
    assert seen > 100 and turned
    # The right ladder sinks, stays down for a time that is luck, and rises.
    phases = [s["side_ladder_1_phase"] for s in states]
    sinks, down, rises = (phases.index(phase) for phase in (1, 2, 3))
    up = phases.index(0, rises)
    assert abs(4 * sinks - 2 * states[0]["side_ladder_1_count"]) <= 4
    assert abs(4 * (down - sinks) - 122) <= 8
    for i in range(rises, up):
        assert abs(Way(states[i]).wait(1, 0) - 4 * (up - i)) <= 8
