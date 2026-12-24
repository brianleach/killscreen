import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_dkong_rivet_route import RIGHT, _state

from killscreen import dkong_rivet_planner
from killscreen.dkong_rivet_planner import DEATH, FIELDS, WALK, RivetPlanner, plan_move
from killscreen.dkong_rivet_route import PLAIN, RIVET_BIT, frames_left, on_rivets
from killscreen.env import KillscreenEnv, resolve_game

GAME = resolve_game("dkong")
START = _state(100, 160, RIGHT)


class _Scripted:
    """An env whose bridge returns the given states."""

    game, frame_skip = GAME, 4

    def __init__(self, state, played=(), sticky=0.0):
        self.last_state, self.sticky_action_prob = state, sticky
        self.held = []
        states = iter([None, *([s[key] for key in FIELDS] for s in played)])

        def step(action, *args, **kw):
            self.held.append(action)
            return next(states, None), None, None

        self._bridge = SimpleNamespace(
            step=step, save_state=lambda name: None, load_state=lambda name: None
        )


def _inputs(*moves):
    return [GAME.action_input_string(move) for move in moves]


def test_set_moves_and_walks_both_go_through_the_guard():
    gone = [i for i in range(8) if i != RIVET_BIT[2, 75]]
    state = _state(60, 160, gone)
    # A set move jumps the gap from further off than the walk.
    assert plan_move("right", (PLAIN, None, []), state, None, "noop") == "jump_right"
    toward = (PLAIN, RIVET_BIT[2, 179], [])
    far = _state(57, 160, gone)
    assert plan_move(WALK, toward, far, None, "noop") == "right"
    assert plan_move("right", toward, _state(221, 160), None, "noop") == "noop"
    assert plan_move("jump", toward, state, None, "jump") == "noop"


@pytest.mark.parametrize(
    "change", [{"mario_alive": 0}, {"step": 0x0D}, {"lives": 2}], ids=["dead", "dying", "life"]
)
def test_a_try_that_loses_the_life_is_worth_the_way_left_less_the_death(change):
    planner = RivetPlanner(_Scripted(START, [START, START | change]), seed=0)
    assert planner._play((PLAIN, None, []), "noop", START) == -frames_left(START) - DEATH


def test_a_try_that_takes_the_last_rivet_is_worth_more_the_sooner():
    done = START | {"rivets_left": 0}
    values = []
    for states in ([done], [START, done]):
        planner = RivetPlanner(_Scripted(START, states), seed=0)
        values.append(planner._play((PLAIN, None, []), "noop", START))
    assert values == [3996, 3992]


@pytest.mark.parametrize(
    ("end", "cost"),
    [
        (_state(120, 160, RIGHT), 0),
        (_state(120, 160, RIGHT, [(130, 170)]), 10),
        (_state(120, 160, RIGHT, [(170, 160)]), 0),
        (_state(120, 160, RIGHT, mario_hammer=1), 200),
    ],
    ids=["clear", "fireball near", "fireball far", "hammer"],
)
def test_a_try_that_lasts_is_worth_the_way_left_and_the_danger(monkeypatch, end, cost):
    monkeypatch.setattr(dkong_rivet_planner, "HORIZON", 2)
    planner = RivetPlanner(_Scripted(START, [START, end]), seed=0)
    assert planner._play((PLAIN, None, []), "noop", START) == -frames_left(end) - cost


def test_a_try_goes_on_until_mario_has_landed(monkeypatch):
    monkeypatch.setattr(dkong_rivet_planner, "HORIZON", 1)
    in_air = _state(110, 150, RIGHT, mario_jumping=1)
    env = _Scripted(START, [in_air, in_air, _state(121, 160, RIGHT)])
    RivetPlanner(env, seed=0)._play((PLAIN, None, []), "noop", START)
    assert len(env.held) == 1 + 3


@pytest.mark.parametrize(
    ("sticky", "held"),
    [(0.0, ("up", "jump", "left", "right")), (1.0, ("up", "up", "up", "up"))],
    ids=["no sticky actions", "every action sticks"],
)
def test_a_try_plays_its_set_moves_then_walks_unless_the_last_action_sticks(
    monkeypatch, sticky, held
):
    monkeypatch.setattr(dkong_rivet_planner, "HORIZON", 3)
    env = _Scripted(START, [START] * 3, sticky=sticky)
    RivetPlanner(env, seed=0)._play((PLAIN, None, ["jump", "left"]), "up", START)
    # The first input is held for the frame the load runs.
    assert env.held == _inputs(*held)


def test_only_a_planner_kept_from_the_luck_draws_a_random_number_for_each_try(monkeypatch):
    monkeypatch.setattr(dkong_rivet_planner, "HORIZON", 1)
    for sees_luck in (True, False):
        env, written = _Scripted(START, [START] * 20), []
        env._bridge.write = written.append
        planner = RivetPlanner(env, seed=0, sees_luck=sees_luck)
        for _ in range(5):
            planner._play((PLAIN, None, []), "noop", START)
        assert len(written) == (0 if sees_luck else 5)
        assert all(list(draw) == [0x6018] for draw in written)
    assert len({draw[0x6018] for draw in written}) > 1


def _planner(state, plain, other):
    """A planner whose tries are worth `other` for the drawn plans and `plain` for the rest."""
    planner = RivetPlanner(_Scripted(state), seed=0)
    planner.tried = []

    def play(plan, last, start):
        planner.tried.append(plan)
        return other if plan[2] else plain

    planner._play = play
    planner._draw = lambda state: (("on", 0), None, ["jump"])
    return planner


def test_a_plain_walk_that_is_safe_and_quick_is_taken_without_a_search():
    here = frames_left(START)
    planner = _planner(START, 97 - here, 0.0)
    assert planner.choose(0) == GAME.action_names().index("right")
    assert planner.tried == [(PLAIN, None, [])] * 4
    assert planner.scores == {"right": 97 - here}


@pytest.mark.parametrize(
    ("state", "plain"),
    [
        (START, 96 - frames_left(START)),
        (START, -frames_left(START) - DEATH),
        (_state(100, 160, RIGHT, [(100, 200)]), 97 - frames_left(START)),
    ],
    ids=["slow", "deadly", "fireball below"],
)
def test_otherwise_other_plans_are_tried(state, plain):
    planner = _planner(state, plain, 5000.0)
    assert planner.choose(0) == GAME.action_names().index("jump")
    assert planner.scores == {"jump": 5000.0}
    # The plain walk four times, 18 plans once, the best eight of them two times more and the
    # best four once more.
    assert len(planner.tried) == 4 + 18 + 8 * 2 + 4


def test_one_lost_life_in_four_tries_calls_for_a_search():
    planner = _planner(START, 0.0, 5000.0)
    here = frames_left(START)
    tries = iter([2000.0, 2000.0, 2000.0, -here - DEATH])
    play = planner._play
    planner._play = lambda plan, last, start: next(tries, None) or play(plan, last, start)
    assert planner.choose(0) == GAME.action_names().index("jump")


def test_a_plan_is_followed_for_five_steps_then_made_anew():
    env = _Scripted(START)
    planner = RivetPlanner(env, seed=0)
    made = []
    planner._plan = lambda state, last: made.append(last) or (PLAIN, None, ["left"] * 3)
    left, right = (GAME.action_names().index(move) for move in ("left", "right"))
    assert [planner.choose(0) for _ in range(6)] == [left, left, left, right, right, left]
    assert made == ["noop"] * 2
    planner.forget()
    assert (planner.plan, planner.age, planner.before) == ((PLAIN, None, []), 0, None)


def test_a_drawn_plan_goes_for_a_rivet_that_is_left():
    planner = RivetPlanner(_Scripted(START), seed=0)
    goals = {planner._draw(START)[1] for _ in range(200)}
    assert goals == {None, *RIGHT}


@pytest.mark.parametrize("change", [{"screen": 1}, {"mario_alive": 0}])
def test_other_screens_and_lost_lives_are_refused(change):
    planner = RivetPlanner(_Scripted(START | change), seed=0)
    with pytest.raises(ValueError, match="only knows the rivet screen"):
        planner.choose(0)


ARRIVAL = os.environ.get("KILLSCREEN_DKONG_ARRIVAL")


@pytest.mark.skipif(
    not (os.environ.get("KILLSCREEN_ROM_PATH") and ARRIVAL),
    reason="needs KILLSCREEN_ROM_PATH, and KILLSCREEN_DKONG_ARRIVAL from save_arrivals.py",
)
@pytest.mark.parametrize("sees_luck", [True, False])
def test_planning_leaves_the_live_game_where_an_unplanned_one_would_be(sees_luck):
    planned = KillscreenEnv("dkong", obs_mode="rivets")
    plain = KillscreenEnv("dkong", obs_mode="rivets", sticky_action_prob=0.0)
    ram = (0x6000, 0xC00)
    try:
        for env in (planned, plain):
            env._bridge.add_state("arrival", Path(ARRIVAL))
            env.reset(seed=1, options={"state": "arrival", "frames": 1})
        assert on_rivets(planned.last_state) and planned.last_state == plain.last_state
        planner = RivetPlanner(planned, seed=1, plans=2, sees_luck=sees_luck)
        for step in range(12):
            held = planned.game.actions[planned._last_action].name
            wanted = planner.choose(planned._last_action)
            assert (planner.scores is not None) == (step % 5 == 0)
            if planner.scores:
                # The save and the last load leave the game one frame on.
                plain._bridge.step(GAME.action_input_string(held), 1, pixels=False)
            planned.step(wanted)
            plain.step(planned._last_action)
            assert planned.last_state == plain.last_state
        # The loop above compares the fields in the game file; this is all of work RAM.
        planned_ram, plain_ram = (
            env._bridge.step("noop", 1, range_read=ram, pixels=False)[2] for env in (planned, plain)
        )
        assert planned_ram == plain_ram
    finally:
        planned.close()
        plain.close()
