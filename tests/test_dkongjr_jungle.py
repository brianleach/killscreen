import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from killscreen.dkong_planner import RANDOM
from killscreen.dkongjr_jungle_planner import DEATH, HORIZON, JunglePlanner, Plan
from killscreen.dkongjr_jungle_route import (
    KEY_VINE,
    cause_of_death,
    frames_left,
    goals,
    guard,
    jungle,
    on_jungle,
    plain_way,
    snapjaws,
)
from killscreen.dkongjr_vines import Hang, Stand
from killscreen.env import KillscreenEnv, resolve_game

GAME = resolve_game("dkongjr")
NAMES = GAME.action_names()
VINES = ((107, 24, 48), (155, 24, 48), (19, 72, 224), (43, 72, 216), (67, 120, 168))
VINES += ((67, 168, 224), (107, 72, 200), (139, 72, 152), (163, 80, 200), (187, 80, 184))
VINES += ((211, 48, 144), (211, 144, 200), (235, 48, 144), (235, 144, 200))

needs_rom = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)


def _state(x=24, y=232, **fields):
    state = dict.fromkeys(GAME.state_keys(), 0)
    for i, (at, top, bottom) in enumerate(VINES):
        state |= {f"vine_pos_{i}_x": at, f"vine_y0_{i}_y": top, f"vine_y1_{i}_y": bottom}
    state |= {"junior_x": x, "junior_y": y, "junior_alive": 1, "step": 12, "screen": 2}
    state |= {"lives": 3, "level": 1, "junior_faces_right": 1}
    return state | fields


def _jaw(x, y, name="snapjaw_0"):
    return {f"{name}_active": 1, f"{name}_x": x, f"{name}_y": y}


TERRAIN = jungle(_state())


def test_on_jungle_until_he_has_the_key():
    assert on_jungle(_state())
    assert not on_jungle(_state(screen=3))
    assert not on_jungle(_state(step=13))
    assert not on_jungle(_state(junior_has_key=1))


def test_snapjaws_are_mario_s_and_the_ones_that_patrol():
    state = _state(**_jaw(60, 160), **_jaw(211, 90, "release_7"), snapjaw_1_x=9)
    assert snapjaws(state) == [(60, 160), (211, 90)]


@pytest.mark.parametrize(
    ("fields", "cause"),
    [
        (_jaw(35, 230), "snapjaw"),
        (_jaw(100, 232) | {"timeout": 3}, "time"),
        ({"junior_y": 246, "junior_falling": 1}, "water"),
        (_jaw(48, 216) | {"junior_y": 216, "junior_fell_too_far": 1}, "fall"),
    ],
)
def test_cause_of_death(fields, cause):
    assert cause_of_death(_state(junior_alive=0) | fields) == cause


def test_frames_left_fall_along_the_way():
    start, island = Stand(0, 24, 1), Stand(2, 140, 1)
    assert frames_left(TERRAIN, start) > frames_left(TERRAIN, island) > 0
    assert frames_left(TERRAIN, Hang(KEY_VINE, 50, 1)) == 0


@pytest.mark.parametrize(
    ("state", "move", "last", "wanted"),
    [
        (_state(30), "jump_right", "right", "jump_right"),
        (_state(30), "jump_right", "jump", "noop"),  # the button has to come up first
        (_state(30), "jump", "right", "jump"),
        (_state(30), "jump_left", "right", "left"),  # a jump does not turn him
        (_state(68), "jump_right", "right", "noop"),  # could end in the water
        (_state(70), "right", "right", "noop"),  # could walk into it
        (_state(60), "left", "right", "left"),
        (_state(28, 220, junior_jumping=1), "left", "jump", "noop"),
        (_state(43, 150, junior_on_vine=1), "jump", "noop", "noop"),
        (_state(119, 150, junior_on_vine=1), "right", "right", "noop"),  # a fall of 66 pixels
        (_state(119, 200, junior_on_vine=1), "right", "right", "right"),
    ],
)
def test_guard(state, move, last, wanted):
    assert guard(TERRAIN, move, state, last) == wanted


def test_the_plain_way_looks_at_snapjaws_only_with_a_reach():
    climbing = _state(163, 200, junior_on_vine=1)
    assert plain_way(TERRAIN, climbing, "up", 0) == "up"
    above = climbing | _jaw(163, 175)
    assert plain_way(TERRAIN, above, "up", 0) == "up"
    assert plain_way(TERRAIN, above, "up", 32) == "noop"
    assert plain_way(TERRAIN, above, "up", 24) == "up"  # 25 pixels away
    assert plain_way(TERRAIN, climbing | _jaw(163, 230), "up", 32) == "up"  # it is below
    crossing = _state(163, 185, junior_on_vine=1, junior_faces_right=0)
    assert plain_way(TERRAIN, crossing, "up", 32) == "right"
    assert plain_way(TERRAIN, crossing | _jaw(187, 180), "up", 32) == "noop"


def test_the_plain_way_jumps_what_comes_along_the_floor():
    walking = _state(180, 72, junior_faces_right=0)
    assert plain_way(TERRAIN, walking | _jaw(160, 72), "left", 24) == "jump_left"
    assert plain_way(TERRAIN, walking | _jaw(150, 72), "left", 24) == "left"


def test_goals_leave_out_the_key():
    places = {place for goal in goals(TERRAIN) for place in goal}
    assert not any(isinstance(p, Hang) and p.vine < 2 for p in places)
    assert all(place in TERRAIN.frames_to(goal) for goal in goals(TERRAIN) for place in goal)


class _Bridge:
    """Answers each step with the next state of a script, then with its last one."""

    def __init__(self, script):
        self.script, self.at, self.log = script, 0, []

    def save_state(self, name):
        self.log.append(("save", name))

    def load_state(self, name):
        self.log.append(("load", name))
        self.at = 0

    def write(self, values):
        self.log.append(("write", values))

    def step(self, action, frames, reads=None, pixels=True):
        self.log.append((action, frames))
        if reads is None:
            return [], None, None
        self.at = min(self.at + 1, len(self.script) - 1)
        raw = [self._raw(address) for address, _ in reads]
        return raw, None, None

    def _raw(self, address):
        for key, field in GAME.ram.items():
            if [a for a, _ in field.read_specs()] == [address] and key != "junior_pose":
                value = self.script[self.at][key]
                return value * 0x80 if key == "junior_faces_right" else value
        raise KeyError(hex(address))


def _planner(*script, **options):
    env = SimpleNamespace(
        game=GAME, last_state=script[0], _bridge=_Bridge(script), sticky_action_prob=0.0
    )
    env.frame_skip = 4
    planner = JunglePlanner(env, seed=0, **options)
    planner.terrain = TERRAIN
    return planner, env._bridge


def test_a_try_ends_with_the_key_or_a_lost_life():
    planner, _ = _planner(_state(), _state(junior_has_key=1))
    assert planner._play(Plan(0), "noop", _state()) == DEATH - 4
    for end in ({"junior_alive": 0}, {"step": 13}):
        planner, _ = _planner(_state(), _state(**end))
        assert planner._play(Plan(0), "noop", _state()) < -DEATH


def test_a_try_is_worth_the_way_left_and_less_near_a_snapjaw():
    planner, _ = _planner(_state(), _state(30))
    free = planner._play(Plan(0), "noop", _state())
    assert free == -frames_left(TERRAIN, Stand(0, 30, 1))
    planner, _ = _planner(_state(), _state(30, **_jaw(60, 232)))
    assert planner._play(Plan(0), "noop", _state()) == free - 2 * 18


def test_a_try_goes_on_until_he_has_landed():
    air = _state(140, 200, junior_jumping=1)
    planner, bridge = _planner(_state(), *[air] * (HORIZON + 3), _state(146, 224))
    worth = planner._play(Plan(0), "noop", _state())
    assert worth == -frames_left(TERRAIN, Stand(2, 146, 1))
    assert len([entry for entry in bridge.log if entry[1] == 4]) == HORIZON + 4


def test_only_a_planner_without_the_luck_writes_a_random_number():
    for sees_luck in (True, False):
        planner, bridge = _planner(_state(), sees_luck=sees_luck)
        planner._play(Plan(0), "left", _state())
        # The last live action is held for the frame before the load.
        assert bridge.log[:2] == [("left", 1), ("load", "planner")]
        written = [values for kind, values in bridge.log if kind == "write"]
        assert [list(values) for values in written] == ([] if sees_luck else [[RANDOM]])


def test_a_plan_goes_to_its_goal_then_holds_then_takes_the_way():
    planner, _ = _planner(_state())
    goal = frozenset({Stand(0, 40, 1)})
    plan = Plan(0, goal, ("noop", "left"))
    assert planner._move(plan, _state(30), "noop") == ("right", plan)
    move, plan = planner._move(plan, _state(40), "right")
    assert (move, plan) == ("noop", Plan(0, None, ("left",)))
    move, plan = planner._move(plan, _state(40), "noop")
    assert (move, plan) == ("left", Plan(0))
    assert planner._move(plan, _state(30), "noop")[0] == "jump_right"


def test_the_plain_way_is_taken_without_a_search_when_it_lives_and_gets_on():
    planner, _ = _planner(_state())
    planner._search = lambda *args: pytest.fail("searched")
    planner._play = lambda plan, last, start: 0.0
    assert planner.choose(0) == NAMES.index("right")
    assert planner.scores == {"right": 0.0}
    planner.choose(0)
    assert planner.scores is None


def test_the_best_plan_is_followed_and_its_first_move_scored():
    planner, bridge = _planner(_state())
    wait = Plan(0, None, ("noop",) * 10)
    planner._play = lambda plan, last, start: -100.0 if plan == wait else -9000.0
    assert planner.choose(0) == NAMES.index("noop")
    assert planner.scores["noop"] == -100.0
    assert planner.plan == wait._replace(holds=("noop",) * 9)
    assert bridge.log[-1] == ("load", "planner")
    planner.forget()
    assert planner.plan == Plan(0)


def _planned_at(planner, states):
    """The steps at which it plans, going through the states."""
    calls, before = [], []
    planner._plan = lambda state, last: calls.append(state) or Plan(0)
    for state in states:
        before.append(len(calls))
        planner.env.last_state = state
        planner.choose(0)
    return [i for i, count in enumerate(before) if ([*before, len(calls)])[i + 1] > count]


def test_plans_are_made_more_often_with_a_snapjaw_near():
    planner, _ = _planner(_state())
    assert _planned_at(planner, [_state()] * 11) == [0, 5, 10]
    near = _state(**_jaw(95, 232))
    planner, _ = _planner(near)
    assert _planned_at(planner, [near] * 5) == [0, 2, 4]
    far = _state(**_jaw(96, 232))
    planner, _ = _planner(far)
    assert _planned_at(planner, [far] * 6) == [0, 5]


def test_he_waits_in_the_air_and_plans_as_soon_as_he_lands():
    air = _state(140, 200, junior_jumping=1)
    planner, _ = _planner(_state())
    states = [_state(), _state(), air, air, _state(146, 224)]
    assert _planned_at(planner, states) == [0, 4]
    planner.env.last_state = air
    assert planner.choose(0) == NAMES.index("noop")
    assert planner.scores is None


def test_one_lost_life_in_the_tries_of_the_plain_way_starts_a_search():
    planner, _ = _planner(_state())
    values = iter([0.0, 0.0, -9000.0])
    planner._play = lambda plan, last, start: next(values)
    planner._search = lambda state, last, plain: [(float(len(plain[1])), Plan(24))]
    planner.choose(0)
    assert planner.scores == {"right": 3.0}
    assert planner.plan == Plan(24)


def test_other_screens_are_refused():
    planner, _ = _planner(_state(screen=3))
    with pytest.raises(ValueError, match="only knows the jungle"):
        planner.choose(0)


@needs_rom
@pytest.mark.parametrize("sees_luck", [True, False])
def test_planning_leaves_the_live_game_where_an_unplanned_one_would_be(sees_luck):
    planned = KillscreenEnv("dkongjr")
    plain = KillscreenEnv("dkongjr", sticky_action_prob=0.0)
    try:
        planned.reset(seed=1)
        plain.reset(seed=1)
        planner = JunglePlanner(planned, seed=1, plans=2, sees_luck=sees_luck)
        plans = 0
        for _ in range(12):
            held = planned.game.actions[planned._last_action].name
            wanted = planner.choose(planned._last_action)
            if planner.scores:
                # The save and the last load leave the game one frame on.
                plain._bridge.step(GAME.action_input_string(held), 1, pixels=False)
                plans += 1
            planned.step(wanted)
            plain.step(planned._last_action)
            assert planned.last_state == plain.last_state
        assert plans == 3
        planned_ram, plain_ram = (
            env._bridge.step("noop", 1, range_read=(0x6000, 0xC00), pixels=False)[2]
            for env in (planned, plain)
        )
        assert planned_ram == plain_ram
    finally:
        planned.close()
        plain.close()


def _recorded(tmp_path, monkeypatch, script):
    log = SimpleNamespace(played=[], forgotten=0)

    class Env:
        game, _last_action, frame_skip, step_states = GAME, 4, 4, ()

        def __init__(self, game, obs_mode, **timing):
            log.mode, self.at = obs_mode, 0

        @property
        def last_state(self):
            return script[self.at]

        def _info(self):
            state = self.last_state
            return {k: state[k] for k in ("lives", "level", "score")} | {
                "level_display": state["level"]
            }

        def reset(self, seed):
            return np.zeros(3), self._info()

        def step(self, action):
            self.at += 1
            log.played.append(action)
            return np.zeros(3), 0.0, self.at == len(script) - 1, False, self._info()

        def close(self):
            pass

    def planner(env, seed, sees_luck):
        log.sees_luck = sees_luck

        def forget():
            log.forgotten += 1

        return SimpleNamespace(choose=lambda last: 3, forget=forget, scores={"up": 1.0})

    path = Path(__file__).resolve().parents[1] / "scripts" / "plan_games.py"
    spec = importlib.util.spec_from_file_location("plan_games", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "KillscreenEnv", Env)
    monkeypatch.setattr(module, "JunglePlanner", planner)
    alone = dict.fromkeys(("barrel_level", "elevator_level", "conveyor_level"))
    log.result = module.play(
        5,
        game="dkongjr",
        out=tmp_path,
        max_steps=20,
        policy=None,
        policy_share=0.0,
        stop_after_level=4,
        keep_lives=False,
        hide_luck=True,
        maze_view="maze",
        **alone,
    )
    return log


def test_a_recorded_game_logs_lost_lives_and_stops_where_no_planner_goes_on(tmp_path, monkeypatch):
    dead = _state(junior_alive=0, **_jaw(30, 232))
    script = [_state(), dead, _state(step=13), _state(lives=2)]
    script += [_state(lives=2, junior_has_key=1), _state(lives=2, screen=3, step=8)]
    script += [_state(lives=2, screen=3)] * 3
    log = _recorded(tmp_path, monkeypatch, script)
    assert log.result["events"] == [["died", 2, "snapjaw", 0], ["cleared_jungle", 1, 2, 4]]
    assert not log.sees_luck
    assert log.played == [3, 0, 0, 3, 0]
    assert log.forgotten == 3
    rows = {p.stem: np.load(p) for p in (tmp_path / "5").glob("*.npy")}
    assert set(rows) == {"actions", "scores", "states", "keys", "held"}
    assert rows["held"].tolist() == [4] * 5
    assert rows["keys"].tolist() == GAME.state_keys()
