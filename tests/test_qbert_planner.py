import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from killscreen import qbert_planner
from killscreen.env import KillscreenEnv, resolve_game
from killscreen.qbert_planner import (
    FIELDS,
    WAIT,
    QbertPlanner,
    Snake,
    paused,
    snake_in,
    touch,
    worth,
)
from killscreen.qbert_route import AFTER_LANDING, COLORS, NUMBER, parts, spot

GAME = resolve_game("qbert")
needs_rom = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)
DONE = dict.fromkeys(COLORS, 2)


def _state(row=5, col=3, **fields):
    """Q*bert ready on a cube, on level 1 with colour 0 to be turned into 2."""
    state = dict.fromkeys(GAME.state_keys(), 0)
    x, y = spot((row, col))
    state |= {"qbert_row": row, "qbert_col": col, "qbert_x": round(x), "qbert_y": round(y)}
    state |= {"qbert_timer": 16, "lives": 3, "color_other": 1, "color_target": 2}
    return state | {"spawn_timer": 100, "freeze_timer": 65535} | fields


def _coily(row, col, timer=32, **fields):
    x, y = spot((row, col))
    coily = {"active": 1, "kind": 48, "row": row, "col": col, "timer": timer}
    coily |= {"x": round(x), "y": round(y)} | fields
    return {"coily": 2} | {f"enemy_0_{key}": value for key, value in coily.items()}


def _planner(state, played=(), sticky=0.25):
    """A planner whose bridge returns the given states, then the last one again."""
    states = [state, *played]
    held = []

    def step(action, frames, reads=None, pixels=False):
        held.append(action)
        if reads is None:
            return [], None, None
        now = states.pop(1) if len(states) > 1 else states[0]
        states[0] = now
        raw = [now[key] >> (8 * i) & 0xFF for key in FIELDS for i in range(GAME.ram[key].size)]
        return raw, None, None

    bridge = SimpleNamespace(step=step, save_state=lambda name: None, load_state=lambda name: None)
    env = SimpleNamespace(
        game=GAME,
        until_ready=True,
        frame_skip=4,
        sticky_action_prob=sticky,
        last_state=state,
        step_states=[],
        _bridge=bridge,
        held=held,
    )
    planner = QbertPlanner(env)
    # Masked fields are read as their own bits, which the raw bytes above already are.
    planner._decode = lambda values: _unpack(values)
    return planner


def _unpack(values):
    at, state = 0, {}
    for key in FIELDS:
        size = GAME.ram[key].size
        state[key] = sum(v << (8 * i) for i, v in enumerate(values[at : at + size]))
        at += size
    return state


def _best(planner, state):
    return planner._search(state, {})[0][1]


def test_it_needs_one_choice_for_each_hop():
    with pytest.raises(ValueError, match="until_ready"):
        QbertPlanner(SimpleNamespace(until_ready=False))


def test_the_search_goes_straight_to_the_last_cube():
    state = _state(5, 3, **DONE | {COLORS[NUMBER[7, 5]]: 0})
    value, moves = _planner(state)._search(state, {})[0]
    assert moves == ("down_left", "down_left")
    assert value > qbert_planner.CLEARED


def test_the_search_leaves_a_cube_that_needs_another_landing_and_comes_back():
    # Level 2, and only the corner he stands on is left, half done.
    state = _state(7, 7, level=4, **DONE | {COLORS[NUMBER[7, 7]]: 1})
    assert _best(_planner(state), state) == ("up_right", "down_left")


def test_the_search_does_not_put_a_landing_off():
    # Waiting before the last landing would end the plan with as many landings made.
    state = _state(5, 3, **DONE | {COLORS[NUMBER[6, 4]]: 0, COLORS[NUMBER[1, 1]]: 0})
    planner = _planner(state)
    moves = _best(planner, state)
    assert moves[0] == "down_left" and WAIT not in moves
    late = [moves for _, moves in planner._search(state, {("down_left",): 1})]
    assert "down_left" not in {moves[0] for moves in late}


def test_from_level_3_the_search_does_not_undo_cubes_on_its_way():
    # Both ways to the last cube take two hops; one cube between is finished and one is not.
    todo = {COLORS[NUMBER[7, 4]]: 0, COLORS[NUMBER[6, 3]]: 0}
    state = _state(5, 3, level=8, **DONE | todo)
    assert _best(_planner(state), state)[:2] == ("down_right", "down_left")


def test_the_search_keeps_away_from_a_ball_it_has_seen_land():
    state = _state(5, 3, **DONE | {COLORS[NUMBER[6, 4]]: 0})
    planner = _planner(state)
    assert _best(planner, state) == ("down_left",)
    ball = spot((6, 4))
    planner.sights = {1 + 4 * k: ({3: ball}, {}) for k in range(12)}
    assert _best(planner, state)[0] != "down_left"
    # Green balls and Slick are there to be caught.
    plain = _planner(state)._search(state, {})[0][0]
    planner.sights = {1 + 4 * k: ({}, {3: ball}) for k in range(12)}
    value, moves = planner._search(state, {})[0]
    assert moves == ("down_left",) and value == pytest.approx(plain + 5)


def test_of_two_plans_as_good_the_search_stays_with_the_one_it_follows():
    state = _state(5, 3, **DONE | {COLORS[NUMBER[6, 3]]: 0, COLORS[NUMBER[6, 4]]: 0})
    for first in ("down_right", "down_left"):
        planner = _planner(state)
        planner.moves = (first,)
        assert _best(planner, state)[0] == first


def test_the_search_does_not_hop_onto_coily_or_wait_until_he_comes():
    state = _state(5, 3, **DONE | {COLORS[NUMBER[6, 4]]: 0}, **_coily(6, 4, timer=20))
    plans = {moves[0]: moves for _, moves in _planner(state)._search(state, {})}
    assert "down_left" not in plans
    assert "up_right" in plans
    # He leaves in 4 frames and lands 24 later.
    assert plans[WAIT][:6] != (WAIT,) * 6


def test_a_hop_that_must_not_be_late_is_worth_less():
    # A ball lands on the corner he is in after one step.
    state = _state(7, 7, **DONE | {COLORS[0]: 0})

    def up_right(sticky):
        planner = _planner(state, sticky=sticky)
        planner.sights = {1 + 4 * k: ({3: spot((7, 7))}, {}) for k in range(1, 12)}
        planner.sights[1] = {3: (29, 164)}, {}
        [(value, moves)] = planner._search(state, {})
        assert moves[0] == "up_right"
        return value

    assert up_right(0.0) - up_right(0.25) == pytest.approx(0.25 * qbert_planner.LIFE)


def test_a_disc_is_taken_with_coily_close_and_left_alone_otherwise():
    far = _state(5, 1, disc_right_4_pos=0x1234)
    assert _best(_planner(far), far)[0] != "up_right"
    near = far | _coily(5, 2, timer=30)
    assert "up_right" in {moves[0] for _, moves in _planner(near)._search(near, {})}
    assert _best(_planner(near), near)[-1] == "up_right"
    # The ride is the whole plan: what the place was worth, the disc and the life.
    for state, snake, disc in ((far, None, qbert_planner.DISC), (near, (5, 2), 100)):
        rides = dict((m[0], v) for v, m in _planner(state, sticky=0)._search(state, {}))
        place = worth(NUMBER[5, 1], parts(state), AFTER_LANDING[0], snake)
        assert rides["up_right"] == pytest.approx(place + disc + qbert_planner.LIFE)


def test_a_plan_that_died_is_not_proposed_again():
    state = _state(5, 3, **DONE | {COLORS[NUMBER[6, 4]]: 0})
    found = _planner(state)._search(state, {("down_left",): 3})
    assert "down_left" not in {moves[0] for _, moves in found}


def test_coily_in_the_air_is_placed_from_his_pixels():
    assert snake_in(_state()) is None
    assert snake_in(_state(**_coily(4, 2, timer=30))) == Snake((4, 2), (4, 2), 14)
    x, y = qbert_planner.in_air((5, 3), (4, 2), 10, 24)
    snake = snake_in(_state(**_coily(4, 2, timer=0, x=round(x), y=round(y))))
    assert snake.before == (5, 3) and snake.leaves == pytest.approx(41 - 10, abs=2)
    # After a leap off the pyramid he falls as another kind.
    assert snake_in(_state(**_coily(4, 2, kind=32))) is None


def test_two_sprites_that_swap_places_touch_between_the_steps():
    assert touch((0, 0), (16, 0), (16, 0), (0, 0))
    assert not touch((0, 0), (16, 0), (0, 12), (16, 12))
    # A slot's new sprite did not come from where its last one was.
    assert not touch((0, 0), (16, 0), (200, 0), (32, 0))


def test_paused_tells_a_death_from_a_disc_ride():
    assert paused(_state(), _state())
    assert not paused(_state(), _state(spawn_timer=96))
    assert not paused(_state(), _state(freeze_timer=300))
    assert not paused(_state(), _state(on_disc=1))
    assert not paused(_state(), _state(qbert_off=1))


def test_worth_counts_landings_left_and_the_way_to_the_nearest():
    cubes = parts(_state(**DONE | {COLORS[NUMBER[7, 5]]: 0}))
    at = NUMBER[5, 3]
    assert worth(at, cubes, AFTER_LANDING[0], None) == -10 - 4
    assert worth(at, cubes, AFTER_LANDING[1], None) == -20 - 4
    # He has to leave the last cube and come back to land on it.
    assert worth(NUMBER[7, 5], cubes, AFTER_LANDING[0], None) == -10 - 4
    assert worth(at, cubes, AFTER_LANDING[0], (6, 3)) == -10 - 4 - qbert_planner.COILY_NEAR[1]
    assert worth(at, parts(_state(**DONE)), AFTER_LANDING[0], None) == qbert_planner.CLEARED


@pytest.mark.parametrize(
    ("end", "result"),
    [
        ({}, (5, False, 1)),
        ({"lives": 2, "spawn_timer": 7}, (5, False, 1)),
        (DONE, (5, True, 1)),
        ({"level": 1}, (5, True, 1)),
    ],
    ids=["pause", "life lost", "pause after the last cube", "next round"],
)
def test_a_try_ends_with_a_death_or_a_cleared_round(end, result):
    going = [_state(qbert_timer=0, spawn_timer=90 - k) for k in range(5)]
    planner = _planner(_state(), [*going, going[-1] | end])
    assert planner._play(("up_left", "up_left"), "noop", _state()) == result
    assert planner.env.held[:3] == ["noop", "up_left", "noop"]


def test_a_try_notes_what_it_saw_and_how_fast_coily_hops():
    ball = {"enemy_2_active": 1, "enemy_2_kind": 17, "enemy_2_x": 50, "enemy_2_y": 60}
    states = [_state(spawn_timer=99 - k, **ball) for k in range(60)]
    for k, timer in {3: 30, 14: 31}.items():
        states[k] |= _coily(4, 2, timer=timer)
    planner = _planner(_state(), states)
    steps, alive, _ = planner._play((), "noop", _state())
    assert (steps, alive) == (qbert_planner.PLAY_STEPS, True)
    # The save and the load leave the live game a frame on, and steps are 4 frames.
    assert planner.sights[1 + 4] == ({2: (50, 60)}, {})
    # He leaves 14 frames after step 4 and 15 after step 15.
    assert planner.coily_hop == 45
    assert planner.hatched == ((4, 2), 1 + 4 * 4 + 14)


def test_a_plan_that_came_through_is_followed_until_little_of_it_is_left():
    state = _state(1, 1)
    planner = _planner(state)
    tries = []

    def play(moves, last, start):
        tries.append(moves)
        return 50, True, len(moves)

    planner._play = play
    names = GAME.action_names()
    first = names[planner.choose(0)]
    assert len(tries) == 1 and planner.scores[first] == max(planner.scores.values())
    row, col = qbert_planner.CUBES[qbert_planner.HOPS[0][first]]
    planner.env.last_state = _state(row, col, **{COLORS[NUMBER[row, col]]: 2}, spawn_timer=50)
    planner.env.step_states = [None] * 9
    second = names[planner.choose(0)]
    assert len(tries) == 1 and second == tries[0][1]
    # A hop that did not start makes the try worthless.
    planner.env.last_state = planner.env.last_state | {"spawn_timer": 46}
    planner.env.step_states = [None]
    planner.choose(0)
    assert len(tries) == 2


def test_with_no_way_out_on_paper_every_hop_is_still_tried():
    planner = _planner(_state(5, 3))
    planner._search = lambda state, died: []
    lasts = {"up_right": 3, "down_right": 9, "down_left": 2, "up_left": 1}
    planner._play = lambda moves, last, start: (lasts[moves[0]], False, 1)
    assert GAME.action_names()[planner.choose(0)] == "down_right"
    assert planner.scores == {}


def test_a_plan_that_is_used_up_is_not_followed_when_every_try_dies():
    planner = _planner(_state(5, 3))
    # Its last hop was made, and the try it came from went on for longer.
    planner.moves, planner.proven = (), 1000
    planner._play = lambda moves, last, start: (4, False, 1)
    assert GAME.action_names()[planner.choose(0)] != WAIT
    assert planner.proven == 0


def test_a_plan_that_came_through_is_kept_when_the_search_then_finds_no_other():
    planner = _planner(_state(5, 3))
    finds = iter([[(1.0, ("up_left",))], [(1.0, ("up_right",))], []])
    planner._search = lambda state, died: next(finds)
    planner._play = lambda moves, last, start: (50, moves == ("up_left",), 1)
    assert GAME.action_names()[planner.choose(0)] == "up_left"
    assert planner.proven == 1 + 50 * 4


def test_it_waits_out_the_pause_after_a_death():
    planner = _planner(_state())
    planner._plan = lambda state, last: ("up_left", "up_left")
    assert planner.choose(0) == GAME.action_names().index("up_left")
    assert planner.choose(0) == 0
    assert planner.scores is None and planner.moves == ()


@needs_rom
def test_planning_leaves_the_live_game_where_an_unplanned_one_would_be():
    planned = KillscreenEnv("qbert", obs_mode="qbert", until_ready=True)
    plain = KillscreenEnv("qbert", obs_mode="qbert", sticky_action_prob=0.0)
    ram = (0x0D00, 0x200)
    try:
        planned.reset(seed=1)
        plain.reset(seed=1)
        planner = QbertPlanner(planned)
        advance, ran = planned._advance, []

        def noted(action):
            result = advance(action)
            ran.append(planned._last_action)
            return result

        planned._advance = noted
        for _ in range(6):
            held, before = planned.game.actions[planned._last_action].name, planner.frame
            wanted = planner.choose(planned._last_action)
            if planner.frame > before + 4 * len(planned.step_states):
                # The save and the last load leave the game one frame on.
                plain._bridge.step(GAME.action_input_string(held), 1, pixels=False)
            ran.clear()
            planned.step(wanted)
            for action in ran:
                plain.step(action)
            assert planned.last_state == plain.last_state
        assert planned.last_state["score"] >= 75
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


SETTINGS = {"policy": None, "policy_share": 0.0, "hide_luck": False, "maze_view": "maze"}
SETTINGS |= dict.fromkeys(("barrel_level", "elevator_level", "conveyor_level"))
SETTINGS |= {"stop_after_level": 4, "keep_lives": False}


@needs_rom
def test_plan_games_writes_a_row_for_each_hop(tmp_path):
    result = _plan_games().play(3, game="qbert", out=tmp_path, max_steps=5, **SETTINGS)
    rows = {p.stem: np.load(p) for p in (tmp_path / "3").glob("*.npy")}
    assert set(rows) == {"actions", "scores", "states", "keys", "held"}
    assert rows["states"].shape == (6, len(GAME.state_keys()))
    assert rows["scores"].shape == (5, len(GAME.actions))
    timer = rows["keys"].tolist().index("qbert_timer")
    assert (rows["states"][:, timer] == 16).all()
    taken = rows["scores"][np.arange(5), rows["actions"]]
    assert (taken == np.nanmax(rows["scores"], axis=1)).all()
    assert result["steps"] == 5 and result["frames"] >= 5 * 4


def test_a_recorded_game_names_what_killed_him_and_stops_at_level_4(tmp_path, monkeypatch):
    start = _state()
    ball = {"enemy_2_active": 1, "enemy_2_kind": 17}
    ball |= {"enemy_2_x": start["qbert_x"], "enemy_2_y": start["qbert_y"]}
    # A step from one ready state to the next can hold a whole death.
    script = [
        [start],
        [start | ball, start | {"lives": 2}],
        [start | {"lives": 2, "level": 11}],
        [start | {"lives": 2, "level": 12}],
        [start],
    ]

    class Env:
        game, _last_action, frame_skip = GAME, 0, 4

        def __init__(self, game, obs_mode, frame_skip, until_ready):
            assert (obs_mode, frame_skip, until_ready) == ("qbert", 4, True)
            self.at = 0

        last_state = property(lambda self: script[self.at][-1])
        step_states = property(lambda self: script[self.at])

        def _info(self):
            state = self.last_state
            return {k: state[k] for k in ("lives", "level", "score")} | {
                "level_display": state["level"] + 1,
                "dots_remaining": None,
            }

        def reset(self, seed):
            return np.zeros(3), self._info()

        def step(self, action):
            self.at += 1
            return np.zeros(3), 0.0, False, False, self._info()

        def close(self):
            pass

    module = _plan_games()
    monkeypatch.setattr(module, "KillscreenEnv", Env)
    planner = SimpleNamespace(choose=lambda last: 2, scores={"down_right": 1.0})
    monkeypatch.setattr(module, "QbertPlanner", lambda env: planner)
    result = module.play(5, game="qbert", out=tmp_path, max_steps=9, **SETTINGS)
    assert result["events"] == [
        ["died", 1, "red ball", 0],
        ["cleared", 1, 2, 1],
        ["cleared", 12, 2, 2],
    ]
    assert (result["steps"], result["frames"], result["level"]) == (3, 16, 13)


def test_a_game_that_fails_is_named_and_the_others_go_on(tmp_path, monkeypatch, capsys):
    def play(seed, **kwargs):
        if seed == 1:
            raise IndexError("boom")
        return {"seed": seed}

    module = _plan_games()
    monkeypatch.setattr(module, "play", play)
    monkeypatch.setattr(
        module, "ProcessPoolExecutor", lambda workers, mp_context: ThreadPoolExecutor(workers)
    )
    monkeypatch.setattr("sys.argv", ["plan_games.py", "--seeds", "1-3", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="some games failed"):
        module.main()
    lines = sorted(capsys.readouterr().out.splitlines())
    assert lines == [
        '{"seed": 1, "error": "IndexError(\'boom\')"}',
        '{"seed": 2}',
        '{"seed": 3}',
    ]
