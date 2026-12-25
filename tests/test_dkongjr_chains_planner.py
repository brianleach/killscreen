import os
from types import SimpleNamespace

import pytest
from test_dkongjr_chains_route import RIGHT, state_at

from killscreen import dkongjr_chains_planner
from killscreen.dkongjr_chains_planner import (
    DEATH,
    FIELDS,
    QUICK,
    REPLAN_EVERY,
    WALK,
    ChainsPlanner,
    plan_move,
)
from killscreen.dkongjr_chains_route import CLIMB, on_chains
from killscreen.dkongjr_start import CHAINS, start_at
from killscreen.env import KillscreenEnv, resolve_game

GAME = resolve_game("dkongjr")
START = state_at(55, 200, block_1_y=184)
PLAIN = (None, [])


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


def test_a_step_of_a_plan_is_the_way_a_press_or_a_place():
    assert plan_move((None, [WALK]), START, "noop") == "up"
    assert plan_move((8, []), START, "noop") == "right"
    assert plan_move((None, ["down"]), START, "noop") == "down"
    assert [plan_move((None, [at]), START, "noop") for at in (1, 2, 3)] == ["left", "noop", "right"]
    # A goal whose keys are home is dropped, and on the floor there is no place to go to.
    assert plan_move((2, []), state_at(55, 100, (0,)), "noop") == "right"
    assert plan_move((None, [5]), state_at(48, 240, vine=0), "noop") == "jump"


def test_every_kind_of_step_goes_through_the_guard():
    edge = state_at(43, 150, faces=0)
    assert plan_move((None, ["left"]), edge, "noop") == "noop"
    assert plan_move((None, [0]), edge, "noop") == "noop"


@pytest.mark.parametrize("change", [{"junior_alive": 0}, {"step": 13}], ids=["hit", "dying"])
def test_a_try_that_loses_the_life_is_worth_more_the_later(change):
    planner = ChainsPlanner(_Scripted(START, [START, START | change]), seed=0)
    assert planner._play(PLAIN, "noop", START) == 4 - DEATH


@pytest.mark.parametrize("step", [12, 22])
def test_a_try_that_pushes_the_last_key_home_is_worth_more_the_sooner(step):
    done = START | {"keys_left": 0, "step": step}
    planner = ChainsPlanner(_Scripted(START, [START, done]), seed=0)
    assert planner._play(PLAIN, "noop", START) == DEATH - 4


def test_the_empty_memory_of_a_new_life_is_no_clear():
    gone = START | {"keys_left": 0, "step": 10, "lives": 2}
    planner = ChainsPlanner(_Scripted(START, [gone]), seed=0)
    assert planner._play(PLAIN, "noop", START) == -DEATH


def test_a_try_that_lasts_is_worth_the_frames_it_gained(monkeypatch):
    monkeypatch.setattr(dkongjr_chains_planner, "HORIZON", 1)
    higher = state_at(55, 197, block_1_y=181)
    planner = ChainsPlanner(_Scripted(START, [higher]), seed=0)
    assert planner._play(PLAIN, "noop", START) == pytest.approx(3 * CLIMB)


@pytest.mark.parametrize(
    ("sticky", "held"),
    [(0.0, ("down", "noop", "left", "up")), (1.0, ("down", "down", "down", "down"))],
    ids=["no sticky actions", "every action sticks"],
)
def test_a_try_plays_its_steps_then_the_way_unless_the_last_action_sticks(
    monkeypatch, sticky, held
):
    monkeypatch.setattr(dkongjr_chains_planner, "HORIZON", 3)
    env = _Scripted(START, [START] * 3, sticky=sticky)
    ChainsPlanner(env, seed=0)._play((None, ["noop", "left"]), "down", START)
    # The first input is held for the frame the load runs.
    assert env.held == _inputs(*held)


def test_only_a_planner_kept_from_the_luck_draws_a_random_number_for_each_try(monkeypatch):
    monkeypatch.setattr(dkongjr_chains_planner, "HORIZON", 1)
    for sees_luck in (True, False):
        env, written = _Scripted(START, [START] * 20), []
        env._bridge.write = written.append
        planner = ChainsPlanner(env, seed=0, sees_luck=sees_luck)
        for _ in range(5):
            planner._play(PLAIN, "noop", START)
        assert len(written) == (0 if sees_luck else 5)
        assert all(list(draw) == [0x6018] for draw in written)
    assert len({draw[0x6018] for draw in written}) > 1


def _planner(plain):
    """A planner whose drawn plans are worth 500 and the plain way the values given."""
    planner = ChainsPlanner(_Scripted(START), seed=0)
    planner.tried, values = [], iter(plain)

    def play(plan, last, start):
        planner.tried.append(plan)
        return 500.0 if plan[1] else next(values, plain[-1])

    planner._play = play
    planner._draw = lambda state: (None, ["down"])
    return planner


def test_a_plain_way_that_is_safe_and_quick_is_taken_without_a_search():
    planner = _planner([QUICK] * 4)
    assert planner.choose(0) == GAME.action_names().index("up")
    assert planner.tried == [PLAIN] * 4
    assert planner.scores == {"up": QUICK}


@pytest.mark.parametrize("plain", [[QUICK - 1], [QUICK, QUICK, QUICK, -DEATH]])
def test_otherwise_other_plans_are_tried(plain):
    planner = _planner(plain)
    assert planner.choose(0) == GAME.action_names().index("down")
    assert planner.scores["down"] == 500.0
    # The plain way four times, 21 plans once, the best eight of them two times more and the
    # best four once more.
    assert len(planner.tried) == 4 + 21 + 8 * 2 + 4


def test_a_plan_is_followed_for_some_steps_then_made_anew():
    planner = ChainsPlanner(_Scripted(START), seed=0)
    made = []
    planner._plan = lambda state, last: made.append(last) or (None, ["down"] * 2)
    up, down = (GAME.action_names().index(move) for move in ("up", "down"))
    moves = [planner.choose(0) for _ in range(REPLAN_EVERY + 1)]
    assert moves == [down, down] + [up] * (REPLAN_EVERY - 2) + [down]
    assert made == ["noop"] * 2
    planner.forget()
    assert (planner.plan, planner.age) == (PLAIN, 0)


def test_drawn_plans_go_for_keys_that_are_left_and_places_on_the_chains():
    planner = ChainsPlanner(_Scripted(START), seed=0)
    state = state_at(211, 120, (0, 2, 3, 4, 5), faces=RIGHT)
    plans = [planner._draw(state) for _ in range(300)]
    assert {goal for goal, _ in plans} == {None, 20, 21}
    places = {step for _, steps in plans for step in steps if isinstance(step, int)}
    assert min(places) >= 1 and max(places) == 21


@pytest.mark.parametrize("change", [{"screen": 2}, {"junior_alive": 0}])
def test_other_screens_and_lost_lives_are_refused(change):
    planner = ChainsPlanner(_Scripted(START | change), seed=0)
    with pytest.raises(ValueError, match="only knows the chains"):
        planner.choose(0)


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
@pytest.mark.parametrize("sees_luck", [True, False])
def test_planning_leaves_the_live_game_where_an_unplanned_one_would_be(sees_luck):
    planned = KillscreenEnv("dkongjr")
    plain = KillscreenEnv("dkongjr", sticky_action_prob=0.0)
    ram = (0x6000, 0xC00)
    try:
        for env in (planned, plain):
            env.reset(seed=1)
            start_at(env, 1, CHAINS)
        assert on_chains(planned.last_state) and planned.last_state == plain.last_state
        planner = ChainsPlanner(planned, seed=1, plans=2, sees_luck=sees_luck)
        for step in range(12):
            held = planned.game.actions[planned._last_action].name
            wanted = planner.choose(planned._last_action)
            assert (planner.scores is not None) == (step % REPLAN_EVERY == 0)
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
