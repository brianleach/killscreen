import os
from types import SimpleNamespace

import pytest
from test_dkong_elevator_route import _ride, _state

from killscreen import dkong_elevator_planner
from killscreen.dkong_elevator_crossing import Crossing
from killscreen.dkong_elevator_planner import (
    DEATH,
    FIELDS,
    PASS,
    WALK,
    ElevatorPlanner,
    plan_move,
    walk,
)
from killscreen.dkong_elevator_route import CLEARED_STEP, ELEVATOR_SCREEN, SPRINGS, frames_left
from killscreen.dkong_planner import RANDOM
from killscreen.dkong_start import start_at
from killscreen.env import KillscreenEnv, resolve_game

GAME = resolve_game("dkong")
START = _state(82, 128)
GATE = _state(30, 184)
NAMES = GAME.action_names()


class _Scripted:
    """An env whose bridge returns the given states, then the last of them for good."""

    game, frame_skip, sticky_action_prob = GAME, 4, 0.0

    def __init__(self, state, played=()):
        self.last_state = state
        self.held, self.written = [], []
        states = iter([None, *played])
        last = played[-1] if played else state

        def step(action, *args, **kw):
            self.held.append(action)
            state = next(states, last)
            return state and [state[key] for key in FIELDS], None, None

        self._bridge = SimpleNamespace(
            step=step,
            write=self.written.append,
            save_state=lambda name: None,
            load_state=lambda name: None,
        )


def _planner(state, worth):
    """A planner whose tries of a plan come out as `worth(plan)` says."""
    planner = ElevatorPlanner(_Scripted(state), seed=0)
    planner.tried = []

    def play(plan, last, start, horizon):
        planner.tried.append(plan)
        return worth(plan)

    planner._play = play
    return planner


@pytest.mark.parametrize(
    ("how", "move"),
    [("on", "right"), ("jump", "jump_right"), ("wait", "noop"), ("flee", "left")],
)
def test_a_plan_treats_a_fireball_ahead_in_its_own_way(how, move):
    fire, came = (_state(80, 128, fires=[(x, 128)]) for x in (100, 103))
    assert walk(fire, came, (how, 30), 0) == move
    assert walk(fire, came, (how, 19), 0) == "right"


def test_a_plan_can_keep_mario_in_one_place():
    assert [walk(_state(x, 128), None, ("go", 90), 0) for x in (85, 89, 95)] == [
        "right",
        "noop",
        "left",
    ]


def test_set_moves_go_through_the_guard():
    plan = (PASS, 0, [])
    assert plan_move("right", plan, _ride(125, 160), None, "noop") == "noop"
    assert plan_move("jump", plan, START, None, "jump") == "noop"
    assert plan_move(WALK, plan, START, None, "noop") == "right"


@pytest.mark.parametrize("change", [{"mario_alive": 0}, {"step": 0x0D}, {"lives": 2}])
def test_a_try_that_loses_the_life_is_worth_the_way_left_less_the_death(change):
    planner = ElevatorPlanner(_Scripted(START, [START, START | change]), seed=0)
    value, lived, _ = planner._play((PASS, 0, []), "noop", START, 40)
    assert (value, lived) == (-frames_left(START) - DEATH + 20, False)


def test_a_try_that_clears_the_screen_is_worth_more_the_sooner():
    done = START | {"step": CLEARED_STEP}
    values = []
    for states in ([done], [START, done]):
        planner = ElevatorPlanner(_Scripted(START, states), seed=0)
        values.append(planner._play((PASS, 0, []), "noop", START, 40)[:2])
    assert values == [(996, True), (992, True)]


def test_a_try_goes_on_until_mario_has_landed():
    in_air = _state(94, 120, mario_jumping=1)
    env = _Scripted(START, [in_air, in_air, _state(103, 128)])
    value, lived, end = ElevatorPlanner(env, seed=0)._play((PASS, 0, []), "noop", START, 1)
    assert len(env.held) == 1 + 3
    assert (value, lived) == (-frames_left(end), True)


@pytest.mark.parametrize("sees_luck", [True, False])
def test_a_try_draws_its_own_luck_unless_the_planner_sees_the_games(sees_luck):
    env = _Scripted(START)
    planner = ElevatorPlanner(env, seed=0, sees_luck=sees_luck)
    for _ in range(20):
        planner._play((PASS, 0, []), "noop", START, 1)
    drawn = {values[RANDOM] for values in env.written}
    assert not drawn if sees_luck else len(drawn) > 10


def test_a_plain_way_that_is_safe_and_quick_is_taken_without_a_search():
    worth = 9 - frames_left(START)
    planner = _planner(START, lambda plan: (worth, True, START))
    assert planner.choose(0) == NAMES.index("right")
    assert planner.tried == [(PASS, 0, [])] * 4
    assert planner.scores == {"right": worth}


@pytest.mark.parametrize(("gain", "lived"), [(8, True), (9, False)], ids=["slow", "deadly"])
def test_otherwise_other_plans_are_tried_and_must_be_better_by_more_than_chance(gain, lived):
    here = -frames_left(START)

    def worth(better):
        return lambda plan: (here + gain + (better if plan[2] == ["jump"] else 0), lived, START)

    for better, move in ((dkong_elevator_planner.FAVOUR + 1, "jump"), (39, "right")):
        planner = _planner(START, worth(better))
        planner._draw = lambda: (PASS, 0, ["jump"])
        assert planner.choose(0) == NAMES.index(move)
        assert len(planner.tried) > 4


def test_mario_leaves_a_safe_ledge_only_when_the_way_beyond_comes_out_well():
    past = _state(119, 150)
    stay = _planner(GATE, lambda plan: (0.0, True, GATE))
    assert stay.choose(0) == NAMES.index("noop") and stay.waited == 1
    # Three ways, each dropped at its first failure.
    assert len(stay.tried) == 3
    go = _planner(GATE, lambda plan: (float(plan[1]), True, past))
    assert go.choose(0) == NAMES.index("jump_right")
    assert len(go.tried) == 3 * 8 and go.way == (PASS, 12)
    # After ten waits one try in eight may fail.
    tries = iter([(0.0, False, GATE)] + [(0.0, True, past)] * 23)
    late = _planner(GATE, lambda plan: next(tries))
    late.waited = 10
    late.choose(0)
    assert late.waited == 0 and len(late.tried) == 3 * 8


def _on_top(level, **fields):
    """The plain way goes on to the left here, into the spring."""
    springs = [(60, 74, 2), (180, 74, 2)]
    return _state(179, 112, springs=springs, level=level, **fields)


def test_from_level_4_on_the_crossing_is_followed_without_a_search():
    top = _on_top(4)
    worths = Crossing().worths(top, "noop")
    planner = _planner(top, None)
    assert planner.choose(0) == NAMES.index(max(worths, key=worths.get))
    assert planner.scores == worths and not planner.tried
    below = _planner(_on_top(3), lambda plan: (0.0, True, START))
    below.choose(0)
    assert below.tried


def test_a_try_follows_the_crossing_too_and_leaves_no_trace_of_it():
    start, top = _state(210, 104, level=4), _on_top(4)
    worths = Crossing().worths(top, "noop")
    env = _Scripted(start, [top])
    planner = ElevatorPlanner(env, seed=0, plans=0)
    planner._play((PASS, 0, ["noop"]), "noop", start, 2)
    assert env.held[-1] == GAME.action_input_string(max(worths, key=worths.get))
    assert planner.crossing.place is not None
    planner._plan(start, "noop")
    assert planner.crossing.place is None


def test_a_try_plays_a_plans_set_move_on_the_crossing_too():
    start, top = _state(210, 104, level=4), _on_top(4)
    worths = Crossing().worths(top, "noop")
    worst = min(worths, key=worths.get)
    assert worths[worst] < max(worths.values())
    env = _Scripted(start, [top])
    ElevatorPlanner(env, seed=0, plans=0)._play((PASS, 0, ["noop", worst]), "noop", start, 2)
    assert env.held[-1] == GAME.action_input_string(worst)


def test_a_try_does_not_know_where_a_spring_came_in_that_does_not_show():
    _, x, _, _ = SPRINGS[0]
    address = GAME.ram[x].address

    def moved(state, **options):
        env = _Scripted(state)
        planner = ElevatorPlanner(env, seed=0, **options)
        for _ in range(200):
            planner._play((PASS, 0, []), "noop", state, 1)
        return {values[address] for values in env.written if address in values}

    start = {"level": 4, "springs": [(4, 65, 5)]}
    # 5 frames after it came in, and one more for the load. It shows from x 12 on.
    assert moved(_state(82, 128, **start), sees_luck=False) == {
        (248 + entry + 12) % 256 for entry in range(10)
    }
    assert not moved(_state(82, 128, **start), sees_luck=True)
    assert not moved(_state(82, 128, **start | {"level": 3}), sees_luck=False)
    assert not moved(_state(82, 128, level=4, springs=[(12, 65, 5)]), sees_luck=False)


def test_a_plan_is_kept_until_it_is_due_or_somebody_else_moves():
    planner = ElevatorPlanner(_Scripted(START), seed=0)
    made = []

    def plan(state, last):
        made.append(last)
        planner.due = 5
        return PASS, 0, ["left"] * 2

    planner._plan = plan
    left, right, up = (NAMES.index(move) for move in ("left", "right", "up"))
    assert [planner.choose(last) for last in (0, left, left)] == [left, left, right]
    assert made == ["noop"]
    assert planner.choose(left) == right and made == ["noop"]  # the last action stuck
    assert planner.choose(up) == left and made == ["noop", "up"]
    planner.forget()
    assert (planner.plan, planner.due, planner.before) == ((PASS, 0, []), 0, None)


@pytest.mark.parametrize("change", [{"screen": 1}, {"mario_alive": 0}])
def test_other_screens_and_lost_lives_are_refused(change):
    planner = ElevatorPlanner(_Scripted(START | change), seed=0)
    with pytest.raises(ValueError, match="only knows its own screen"):
        planner.choose(0)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_planning_leaves_the_live_game_where_an_unplanned_one_would_be():
    planned = KillscreenEnv("dkong")
    plain = KillscreenEnv("dkong", sticky_action_prob=0.0)
    ram = (0x6000, 0xC00)
    try:
        for env in (planned, plain):
            env.reset(seed=1)
            start_at(env, 2, ELEVATOR_SCREEN)
        plain.step(planned._last_action)
        planned.step(planned._last_action)
        assert planned.last_state == plain.last_state
        planner = ElevatorPlanner(planned, seed=1, plans=1, sees_luck=False)
        plans = 0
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
        # The loop above compares the fields in the game file; this is all of work RAM.
        planned_ram, plain_ram = (
            env._bridge.step("noop", 1, range_read=ram, pixels=False)[2] for env in (planned, plain)
        )
        assert planned_ram == plain_ram
    finally:
        planned.close()
        plain.close()
