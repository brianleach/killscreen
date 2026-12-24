import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from killscreen import dkong_planner
from killscreen.dkong_planner import DYING, FIELDS, DkongPlanner, walk
from killscreen.dkong_route import PLAYING, best_ladder, distance_left, girder_at, route_cost
from killscreen.env import KillscreenEnv, resolve_game

GAME = resolve_game("dkong")
needs_rom = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)


def _state(x, y, barrel=None, **fields):
    state = dict.fromkeys(GAME.state_keys(), 0)
    state |= {"mario_alive": 1, "step": PLAYING, "lives": 3, "level": 1, "screen": 1}
    state |= {"mario_x": x, "mario_y": y} | fields
    if barrel:
        state |= {"barrel_4_status": 1, "barrel_4_x": barrel[0], "barrel_4_y": barrel[1]}
    return state


def test_route_cost_is_the_walk_and_climb_left():
    assert route_cost(5, 140) == 7 + 76 - 48
    assert route_cost(4, 203) == (103 - 79) + route_cost(5, 203)
    assert distance_left(_state(100, 240)) == 103 + distance_left(_state(203, 235))


def test_the_nearer_ladder_is_not_taken_when_it_leads_the_long_way_round():
    assert best_ladder(2, 160) == 131
    assert best_ladder(3, 75) == 91


def test_girder_is_the_highest_one_at_or_below_mario():
    assert girder_at(203, 235) == 0
    assert girder_at(203, 211) == 1
    assert girder_at(100, 60) == 5
    assert girder_at(100, 250) == 0


def test_a_spot_on_a_broken_ladder_is_worth_less_than_walking_on_to_the_full_one():
    # The ladder at x=107 is broken; the full one is at x=203.
    on_broken = distance_left(_state(107, 95, mario_on_ladder=1))
    assert on_broken > distance_left(_state(107, 110)) > distance_left(_state(120, 109))
    assert distance_left(_state(203, 90, mario_on_ladder=1)) < distance_left(_state(203, 103))
    assert walk(_state(107, 95, mario_on_ladder=1), None, 0) == "down"
    assert walk(_state(203, 90, mario_on_ladder=1), None, 0) == "up"


def test_walk_climbs_a_full_ladder_to_its_last_step():
    assert girder_at(203, 215) == 1
    for y in (233, 217, 215, 213):
        assert walk(_state(203, y, mario_on_ladder=1), None, 0) == "up"


def test_walk_goes_to_the_ladder_and_climbs_it():
    assert walk(_state(100, 240), None, 26) == "right"
    assert walk(_state(202, 235), None, 26) == "up"
    assert walk(_state(150, 76), None, 26) == "left"


def test_a_barrel_coming_close_is_jumped():
    near = _state(100, 240, barrel=(120, 238))
    assert walk(near, _state(100, 240, barrel=(125, 238)), 26) == "jump_right"
    assert walk(near, None, 26) == "jump_right"
    # An empty slot keeps the x of the barrel that last used it.
    assert walk(near, _state(100, 240, barrel_4_x=105), 26) == "jump_right"
    assert walk(_state(100, 240, barrel=(80, 238)), None, 26) == "jump_left"


@pytest.mark.parametrize(
    ("state", "before", "reach"),
    [
        (_state(100, 240, barrel=(120, 238)), None, 0),
        (_state(100, 240, barrel=(120, 238)), None, 19),
        (_state(100, 240, barrel=(120, 238)), _state(100, 240, barrel=(115, 238)), 26),
        (_state(100, 240, barrel=(120, 220)), None, 26),
        (_state(100, 240, barrel=(120, 238), mario_jumping=1), None, 26),
    ],
    ids=["not looking", "out of reach", "rolling away", "on another girder", "in the air"],
)
def test_other_barrels_are_not_jumped(state, before, reach):
    assert walk(state, before, reach) == "right"


def test_it_waits_under_a_ladder_and_backs_down_one_with_a_barrel_on_it():
    assert walk(_state(203, 235, barrel=(203, 200)), None, 26) == "noop"
    assert walk(_state(203, 235, barrel=(203, 200)), None, 0) == "up"
    assert walk(_state(203, 235, barrel=(203, 170)), None, 26) == "up"
    assert walk(_state(203, 225, barrel=(203, 200), mario_on_ladder=1), None, 26) == "down"
    assert walk(_state(203, 225, barrel=(203, 230), mario_on_ladder=1), None, 26) == "up"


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


@pytest.mark.parametrize(
    ("change", "value"),
    [
        ({"screen": 4}, 399),
        ({"step": 0x16}, 399),
        ({"mario_alive": 0}, -299 - route_cost(0, 100)),
        ({"step": DYING}, -299 - route_cost(0, 100)),
        ({"lives": 2}, -299 - route_cost(0, 100)),
    ],
)
def test_a_try_ends_when_mario_dies_or_the_screen_is_cleared(change, value):
    start = _state(100, 240)
    planner = DkongPlanner(_Scripted(start, [start, start | change]), seed=0)
    assert planner._play((0, []), "noop", start) == value


def test_a_try_that_lasts_is_worth_how_near_the_top_it_ends(monkeypatch):
    monkeypatch.setattr(dkong_planner, "HORIZON", 2)
    start, end = _state(100, 240), _state(110, 240)
    planner = DkongPlanner(_Scripted(start, [start, end]), seed=0)
    assert planner._play((0, []), "noop", start) == -route_cost(0, 110)


@pytest.mark.parametrize(
    ("sticky", "held"),
    [(0.0, ("up", "jump", "left", "right")), (1.0, ("up", "up", "up", "up"))],
    ids=["no sticky actions", "every action sticks"],
)
def test_a_try_plays_its_set_moves_then_walks_unless_the_last_action_sticks(
    monkeypatch, sticky, held
):
    monkeypatch.setattr(dkong_planner, "HORIZON", 3)
    start = _state(100, 240)
    env = _Scripted(start, [start] * 3, sticky=sticky)
    DkongPlanner(env, seed=0)._play((0, ["jump", "left"]), "up", start)
    # The first input is held for the frame the load runs.
    assert env.held == _inputs(*held)


def test_only_a_planner_kept_from_the_luck_draws_a_random_number_for_each_try(monkeypatch):
    monkeypatch.setattr(dkong_planner, "HORIZON", 1)
    start = _state(100, 240)
    for sees_luck in (True, False):
        env, written = _Scripted(start, [start] * 20), []
        env._bridge.write = written.append
        planner = DkongPlanner(env, seed=0, sees_luck=sees_luck)
        for _ in range(5):
            planner._play((0, []), "noop", start)
        assert len(written) == (0 if sees_luck else 5)
        assert all(list(draw) == [0x6018] for draw in written)
    assert len({draw[0x6018] for draw in written}) > 1


def test_a_try_does_not_jump_a_barrel_it_saw_roll_away(monkeypatch):
    monkeypatch.setattr(dkong_planner, "HORIZON", 2)
    start, later = _state(100, 240, barrel=(110, 238)), _state(100, 240, barrel=(120, 238))
    env = _Scripted(start, [later, later])
    DkongPlanner(env, seed=0)._play((26, []), "noop", start)
    assert env.held == _inputs("noop", "jump_right", "right")


def test_the_live_game_does_not_jump_a_barrel_it_saw_roll_away():
    env = _Scripted(_state(100, 240, barrel=(110, 238)))
    planner = DkongPlanner(env, seed=0)
    planner._plan = lambda state, last: (26, [])
    assert planner.choose(0) == GAME.action_names().index("jump_right")
    env.last_state = _state(100, 240, barrel=(120, 238))
    assert planner.choose(0) == GAME.action_names().index("right")


def _planner_worth(state, worth):
    """A planner whose tries are worth what `worth` says for their plan's first move."""
    planner = DkongPlanner(_Scripted(state), seed=0)
    drawn = iter([(0, [move]) for move in worth if move != "right"] + [(0, ["noop"])] * 14)
    planner._draw = lambda: next(drawn)
    # The plans that only walk are worth a little less the further off they jump barrels.
    planner._play = lambda plan, last, start: worth[plan[1][0] if plan[1] else "right"] - plan[0]
    return planner


def test_scores_hold_the_best_replayed_plan_of_each_first_move():
    # Three plans walk right, so of the rest only the best one is replayed.
    worth = {"right": 5.0, "jump": 9.0, "left": -30.0, "noop": -40.0}
    planner = _planner_worth(_state(100, 240), worth)
    assert planner.choose(0) == GAME.action_names().index("jump")
    assert planner.scores == {"right": 5.0, "jump": 9.0}
    for _ in range(dkong_planner.REPLAN_EVERY - 1):
        assert planner.choose(0) == GAME.action_names().index("right")
        assert planner.scores is None
    planner._plan = lambda state, last: (0, ["up"])
    assert planner.choose(0) == GAME.action_names().index("up")


def test_a_replay_can_overturn_the_first_try():
    planner = DkongPlanner(_Scripted(_state(100, 240)), seed=0, plans=1)
    planner._draw = lambda: (0, ["jump"])
    jumps = iter([100.0, -300.0, -300.0, -300.0])
    planner._play = lambda plan, last, start: next(jumps) if plan[1] else 0.0
    assert planner.choose(0) == GAME.action_names().index("right")
    assert planner.scores == {"jump": -200.0, "right": 0.0}


def test_the_rest_of_the_plan_is_tried_again_until_it_is_forgotten():
    planner = DkongPlanner(_Scripted(_state(100, 240)), seed=0)
    planner.plan = (20, ["left"] * 3)
    planner._play = lambda plan, last, start: 1.0 if plan == (20, ["left"] * 3) else 0.0
    planner.choose(0)
    assert planner.plan == (20, ["left"] * 2)
    planner.forget()
    assert (planner.plan, planner.age, planner.before) == ((0, []), 0, None)


def test_other_screens_are_refused():
    planner = DkongPlanner(_Scripted(_state(100, 240, screen=4)), seed=0)
    with pytest.raises(ValueError, match="only knows the barrel screen, not 4"):
        planner.choose(0)


@needs_rom
@pytest.mark.parametrize("sees_luck", [True, False])
def test_planning_leaves_the_live_game_where_an_unplanned_one_would_be(sees_luck):
    planned = KillscreenEnv("dkong", obs_mode="dkong")
    plain = KillscreenEnv("dkong", obs_mode="dkong", sticky_action_prob=0.0)
    ram = (0x6000, 0xC00)
    try:
        planned.reset(seed=1)
        plain.reset(seed=1)
        planner = DkongPlanner(planned, seed=1, plans=2, sees_luck=sees_luck)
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
        assert planned.last_state["mario_x"] > 70
        # The loop above compares the fields in the game file; this is all of work RAM.
        planned_ram, plain_ram = (
            env._bridge.step("noop", 1, range_read=ram, pixels=False)[2] for env in (planned, plain)
        )
        assert planned_ram == plain_ram
    finally:
        planned.close()
        plain.close()


def _plan_games():
    path = Path(__file__).resolve().parents[1] / "scripts" / "plan_games.py"
    spec = importlib.util.spec_from_file_location("plan_games", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_rom
def test_plan_games_writes_dkong_rows_pretrain_can_read(tmp_path):
    settings = {"policy": None, "policy_share": 0.0, "hide_luck": False}
    settings |= {
        "barrel_level": None,
        "elevator_level": None,
        "conveyor_level": None,
        "maze_view": "maze",
        "keep_lives": False,
        "stop_after_level": 4,
    }
    _plan_games().play(3, game="dkong", out=tmp_path, max_steps=7, **settings)
    rows = {p.stem: np.load(p) for p in (tmp_path / "3").glob("*.npy")}
    assert set(rows) == {"actions", "scores", "states", "keys", "held"}
    assert rows["states"].shape == (8, len(GAME.state_keys()))
    assert rows["keys"].tolist() == GAME.state_keys()
    assert rows["scores"].shape == (7, len(GAME.actions))
    planned = np.isfinite(rows["scores"]).any(axis=1)
    assert planned.tolist() == [True, False, False, False, False, True, False]
    taken = rows["scores"][np.arange(7), rows["actions"]]
    assert (taken[planned] == np.nanmax(rows["scores"][planned], axis=1)).all()


def _recorded(tmp_path, monkeypatch, script, **options):
    """Records a game whose env goes through the states in `script`, with a barrel planner that
    always wants to go right, a rivet planner that always wants to go left and an elevator planner
    that always wants to go up."""
    log = SimpleNamespace(held=[], forgotten=[], played=[], modes=[])

    class Env:
        game, _last_action, frame_skip, step_states = GAME, 4, 4, ()

        def __init__(self, game, obs_mode, **timing):
            log.modes.append(obs_mode)
            self.at = 0

        @property
        def last_state(self):
            return script[self.at]

        def _info(self):
            state = self.last_state
            return {k: state[k] for k in ("lives", "level", "score")} | {
                "level_display": state["level"],
                "dots_remaining": None,
            }

        def reset(self, seed):
            return np.zeros(3), self._info()

        def step(self, action):
            self.at += 1
            log.played.append(action)
            return np.zeros(3), 0.0, self.at == len(script) - 1, False, self._info()

        def close(self):
            pass

    def planner(name, action):
        return SimpleNamespace(
            choose=lambda last: log.held.append(last) or action,
            forget=lambda: log.forgotten.append(name),
            scores={"right": 1.0},
        )

    def barrel_planner(env, seed, sees_luck):
        log.sees_luck = sees_luck
        return planner("barrels", 2)

    def elevator_planner(env, seed, sees_luck):
        log.elevators_see_luck = sees_luck
        return planner("elevators", 3)

    def rivet_planner(env, seed, sees_luck):
        log.rivets_see_luck = sees_luck
        return planner("rivets", 1)

    def start_at(env, level, screen):
        log.started = (level, screen)
        return np.zeros(3), env._info()

    module = _plan_games()
    monkeypatch.setattr(module, "KillscreenEnv", Env)
    monkeypatch.setattr(module, "start_at", start_at)
    monkeypatch.setattr(module, "DkongPlanner", barrel_planner)
    monkeypatch.setattr(module, "RivetPlanner", rivet_planner)
    monkeypatch.setattr(module, "ElevatorPlanner", elevator_planner)
    monkeypatch.setattr(module, "ConveyorPlanner", lambda env, seed, sees_luck: planner("pies", 6))
    if "view" in options:
        policy = (lambda obs: 5, options["view"])

        def load_policy(path, views):
            log.views = views
            return policy

        monkeypatch.setattr(module, "load_policy", load_policy)
    settings = {"policy": "a.pt" if "view" in options else None, "policy_share": 1.0}
    settings |= {
        key: options.get(key)
        for key in ("barrel_level", "elevator_level", "conveyor_level", "hide_luck")
    }
    settings |= {"maze_view": "maze", "stop_after_level": 4, "keep_lives": False}
    log.result = module.play(5, game="dkong", out=tmp_path, max_steps=20, **settings)
    return log


RIVETS = {"screen": 4, "rivets_left": 8}


def test_a_recorded_game_logs_lost_lives_and_stops_when_the_level_is_cleared(tmp_path, monkeypatch):
    start = _state(100, 240, bonus_left=1)
    # The bonus timer takes a life with mario_alive still set.
    script = [start, start | {"mario_alive": 0}, start | {"step": DYING}]
    script += [start | {"lives": 2}] * 2
    rivets = start | {"lives": 2} | RIVETS
    script += [rivets | {"step": 8}, rivets, rivets, rivets | {"level": 2}]
    script += [rivets | {"level": 2}] * 3
    log = _recorded(tmp_path, monkeypatch, script)
    assert log.modes == ["dkong"]
    assert log.result["events"] == [
        ["died", 1, 1, 2],
        ["cleared_barrels", 1, 2, 4],
        ["cleared", 1, 2, 7],
    ]
    assert log.result["steps"] == 8
    assert np.load(tmp_path / "5" / "actions.npy").tolist() == [2, 0, 0, 2, 2, 0, 1, 1]
    assert np.load(tmp_path / "5" / "held.npy").tolist() == [4] * 8
    assert log.forgotten == ["barrels", "barrels", "rivets"]
    assert log.held == [4] * 5


def test_one_barrel_screen_of_a_later_level_is_recorded_alone(tmp_path, monkeypatch):
    start = _state(100, 240, level=2)
    script = [start, start, start | {"screen": 3}, start | {"screen": 3}, start]
    log = _recorded(tmp_path, monkeypatch, script, barrel_level=2, hide_luck=True)
    assert log.started == (2, 1)
    assert not log.sees_luck
    assert log.result["events"] == [["cleared_barrels", 2, 3, 1]]
    assert log.result["steps"] == 2


def test_the_elevators_of_a_level_are_recorded_alone_until_the_clear(tmp_path, monkeypatch):
    start = _state(27, 224, level=2, screen=3)
    script = [start, start, start | {"lives": 2}, start | {"step": 0x16, "lives": 2}, start]
    log = _recorded(tmp_path, monkeypatch, script, elevator_level=2, hide_luck=True)
    assert log.started == (2, 3)
    assert not log.elevators_see_luck and not log.rivets_see_luck
    assert log.played == [3, 3, 3]
    assert log.result["events"] == [["died", 2, 0, 1], ["cleared_elevators", 2, 2, 2]]


def test_the_conveyors_of_a_level_are_recorded_alone_until_the_clear(tmp_path, monkeypatch):
    start = _state(60, 240, level=3, screen=2)
    script = [start, start, start | {"step": 0x16}, start]
    log = _recorded(tmp_path, monkeypatch, script, conveyor_level=3, view="conveyors")
    assert log.started == (3, 2) and log.views[0] == "conveyors"
    assert np.load(tmp_path / "5" / "actions.npy").tolist() == [6, 6]
    assert log.result["events"] == [["cleared_conveyors", 3, 3, 1]]


def test_an_elevator_policy_plays_only_games_of_that_screen(tmp_path, monkeypatch):
    start = _state(27, 224, level=2, screen=3)
    options = {"elevator_level": 2, "view": "elevators"}
    log = _recorded(tmp_path / "a", monkeypatch, [start] * 3, **options)
    assert log.modes == ["elevators"] and log.played == [5, 5]
    assert np.load(tmp_path / "a" / "5" / "actions.npy").tolist() == [3, 3]
    assert "elevators" in log.views and "dkong" not in log.views
    log = _recorded(tmp_path / "b", monkeypatch, [_state(100, 240)] * 3, view="dkong")
    assert "elevators" not in log.views


@pytest.mark.parametrize(
    ("view", "on_rivets"),
    [
        ("dkong", 1),
        ("dkong+rivets", 5),
        ("dkong_wide+rivets", 5),
        ("dkong_wide+dkong_levels+rivets", 5),
    ],
)
def test_a_barrel_policy_leaves_the_rivets_to_the_planner(tmp_path, monkeypatch, view, on_rivets):
    start = _state(100, 240)
    script = [start, start, start | RIVETS, start | RIVETS]
    log = _recorded(tmp_path, monkeypatch, script, view=view)
    assert log.modes == [view]
    assert log.played == [5, 5, on_rivets]
    assert np.load(tmp_path / "5" / "actions.npy").tolist() == [2, 2, 1]
