import os
import sys
from pathlib import Path

import numpy as np
import pytest
from frogger_board import GAME, board, rate

from killscreen.frogger_planner import BEAT, HURRY, MOVES, FroggerPlanner, Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plan_games import load_policy, play

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)
PLAY = {
    "policy": None,
    "policy_share": 0.5,
    "stop_after_level": 4,
    "keep_lives": False,
    "hide_luck": False,
    "barrel_level": None,
    "elevator_level": None,
    "conveyor_level": None,
    "maze_view": "maze",
}
RAFTS = {
    "log_top": [60, 145, 230],
    "pairs": [20, 60, 100, 140, 180],
    "log_long": [110, 220],
    "log_short": [70, 150, 230],
    "threes": [60, 110, 160, 240],
}


class FakeEnv:
    game, until_ready, frame_skip, sticky_action_prob = GAME, True, BEAT, 0.25

    def __init__(self, state):
        self.last_state, self.step_states = state, []


def best(table, x, row, held="noop", step=0):
    options = table.options((step, row, x), held)
    chance = table.held[MOVES.index(held)] if held in MOVES else table.free
    assert max(options.values()) == pytest.approx(chance[step, row, x])
    return max(options, key=options.get)


def test_the_way_home_is_worth_more_the_nearer_it_is():
    table = Table(board(lanes=RAFTS), 0.25, 400)
    chances = [table.free[0, row, 120] for row in range(14, 2, -1)]
    assert chances == sorted(chances) and chances[0] > 0.9
    assert best(table, 120, 3) == "up"


def test_a_table_does_not_send_the_frog_under_a_car():
    # The car goes by at 1 pixel a frame: 128 is in its reach for the next frames.
    table = Table(board(lanes=RAFTS | {"car": [150]}, **rate(13, 1)), 0.25, 400)
    assert best(table, 128, 14) != "up" and best(table, 200, 14) == "up"


def test_a_table_has_no_hops_over_the_edges():
    table = Table(board(lanes=RAFTS), 0.25, 400)
    assert "left" not in table.options((0, 14, 24), "noop")
    assert "right" not in table.options((0, 14, 230), "noop")


def test_a_frog_alive_at_the_end_of_a_short_table_is_worth_something():
    # Home is more than 100 frames from the start strip.
    assert 0.7 < Table(board(lanes=RAFTS), 0.25, 100).free[0, 14, 120] < 0.8


def test_a_stick_still_held_does_not_hop_that_way_again():
    table = Table(board(lanes=RAFTS), 0.25, 400)
    assert best(table, 120, 14) == "up"
    assert best(table, 120, 14, held="up") != "up"
    assert table.held[MOVES.index("up")][0, 14, 120] < table.free[0, 14, 120]


def test_a_press_under_a_filled_bay_hops_once_the_river_carries_the_frog_out():
    # On a log going right, under the edge of the first bay, which is filled.
    raft = {"log_top": [60, 145, 230]}
    state = board((26, 3), lanes=RAFTS | raft, home_0_filled=1, homes_filled=1, **rate(3, 1))
    table = Table(state, 0.25, 400)
    at = (0, 3, 26)
    unread = table.options(at, "up", read=False)
    assert unread["up"] == 0 and unread["noop"] == pytest.approx(0.75 * table.idle[at])
    assert table.options(at, "up")["up"] == table.idle_held[at]
    # Five frames earlier the press is not read yet, and is the last action when the step ends.
    before = Table(state | {"frog_x": 21, "log_top_0_x": 55, "log_top_1_x": 140}, 0.25, 400)
    up = MOVES.index("up")
    assert before.hops[up][0, 3, 21] == pytest.approx(HURRY * before.pressed[up][1, 3, 26])
    best = max(before.options((1, 3, 26), "up", read=False).values())
    assert best == pytest.approx(before.pressed[up][1, 3, 26]) and 0.74 < best < 0.75


def test_the_planner_asks_the_game_whether_a_press_was_read(monkeypatch):
    asked = []
    options = Table.options
    monkeypatch.setattr(
        Table, "options", lambda self, at, held, read: asked.append(read) or options(self, at, held)
    )
    for flag in (0, 1):
        FroggerPlanner(FakeEnv(board((120, 14), lanes=RAFTS, held_up=flag))).choose(1)
    assert asked == [False, True]


def test_sticky_actions_make_a_late_hop_a_risk():
    # A tractor gets to the frog in 5 frames: time to hop off now, not 5 frames later.
    state = board((120, 12), lanes=RAFTS | {"tractor": [118]}, **rate(12, 1))
    assert Table(state, 0.0, 400).free[0, 12, 120] > 0.95
    assert 0.7 < Table(state, 0.25, 400).free[0, 12, 120] < 0.8
    # 10 frames off: a stick held for good is let go in time three times in four.
    later = Table(state | {"tractor_0_x": 113}, 0.25, 400)
    assert 0.5 < later.stuck[0, 12, 120] < 0.6 < later.free[0, 12, 120]


def test_no_time_left_means_no_way_home():
    table = Table(board(lanes=RAFTS, time_left=1), 0.25)
    assert table.free[0, 14, 120] == 0 and table.free[0, 3, 120] > 0.9


def test_a_filled_bay_is_no_way_home():
    table = Table(board(lanes=RAFTS, home_2_filled=1), 0.25, 400)
    assert table.free[0, 3, 120] < Table(board(lanes=RAFTS), 0.25, 400).free[0, 3, 120]


def test_the_bay_crocodile_is_waited_out():
    # It bites until bay clock 176, and a hop is in the bay after 6 frames.
    fields = {"lanes": RAFTS, "level": 2, "bay_crocodile": 3}
    early = Table(board((120, 3), bay_clock=165, **fields), 0.25, 400)
    assert best(early, 120, 3) == "noop" and best(early, 120, 3, step=1) == "up"


def test_the_planner_keeps_its_table_until_the_board_changes():
    env = FakeEnv(board((120, 14), RAFTS))
    planner = FroggerPlanner(env)
    assert env.game.actions[planner.choose(0)].name == "up"
    table = planner.table
    assert list(planner.scores) == ["noop", "up", "left", "right"]  # no way down from here
    env.step_states = [env.last_state]
    planner.choose(0)
    assert planner.table is table and planner.frame == BEAT
    # A creature: only the near future is worked out anew.
    env.last_state = env.last_state | {"otter_state": 1, "otter_x": 5, "otter_y": 0x60}
    planner.choose(0)
    assert planner.table is not table and planner.table.steps == 32 and planner.frame == 0
    assert len(planner.table.free) == len(table.free) - 2
    np.testing.assert_array_equal(planner.table.free[40], table.free[42])
    # A car out of place: all of it.
    env.last_state = env.last_state | {"car_count": 1}
    planner.choose(0)
    assert planner.table.steps == 128
    table = planner.table
    env.last_state = env.last_state | {"bay_crocodile": 2}
    planner.choose(0)
    assert planner.table is not table


def test_a_new_frog_with_a_full_clock_gets_a_new_table():
    env = FakeEnv(board((120, 14), RAFTS, time_left=1))
    planner = FroggerPlanner(env)
    planner.choose(0)
    assert planner.scores["up"] == 0
    # An otter alone would have only the near future worked out, over a table that ends sooner.
    otter = {"otter_state": 1, "otter_x": 5, "otter_y": 0x60}
    env.last_state = env.last_state | otter | {"time_left": 60}
    planner.choose(0)
    assert planner.table.steps == 128 and planner.scores["up"] > 0.7


def test_the_planner_needs_its_timing():
    env = FakeEnv(board())
    env.until_ready = False
    with pytest.raises(ValueError, match="until_ready=True, frame_skip=5"):
        FroggerPlanner(env)


def test_a_policy_trained_on_other_steps_is_refused(monkeypatch):
    pytest.importorskip("torch")
    meta = {"obs_mode": "frogger", "frame_skip": 5, "until_ready": True}
    monkeypatch.setattr("killscreen.ppo.load_checkpoint", lambda path: (None, meta))
    assert load_policy("a.pt", ("frogger",))[1] == "frogger"
    meta["until_ready"] = False
    with pytest.raises(ValueError, match="other steps than the planner's"):
        load_policy("a.pt", ("frogger",))


@needs_roms
def test_a_recorded_game_gets_a_frog_home(tmp_path):
    # A game starts on level 1, so one stopped after level 0 is over at once.
    settings = PLAY | {"game": "frogger", "out": tmp_path, "max_steps": 40}
    assert play(1, **settings | {"stop_after_level": 0})["steps"] == 1
    result = play(1, **settings)
    assert result["steps"] == 40 and result["score"] > 600
    folder = tmp_path / "1"
    rows = {name: np.load(folder / f"{name}.npy") for name in ("actions", "held", "scores")}
    assert {len(values) for values in rows.values()} == {40}
    played = np.take_along_axis(rows["scores"], rows["actions"][:, None], axis=1)[:, 0]
    np.testing.assert_array_equal(played, np.nanmax(rows["scores"], axis=1))
    states, keys = np.load(folder / "states.npy"), np.load(folder / "keys.npy").tolist()
    assert keys == GAME.state_keys() and states.shape == (41, len(keys))
    assert states[-1, keys.index("homes_filled")] >= 1


@needs_roms
def test_lost_frogs_are_given_back(tmp_path, monkeypatch):
    up = lambda obs: GAME.action_names().index("up")  # noqa: E731
    monkeypatch.setattr("plan_games.load_policy", lambda path, views: (up, "frogger"))
    own = {"game": "frogger", "out": tmp_path, "max_steps": 120}
    own |= {"policy": "a.pt", "policy_share": 1.0, "keep_lives": True}
    result = play(1, **PLAY | own)
    assert [event[0] for event in result["events"]].count("died") > 3
    assert result["steps"] == 120 and result["lives"] == 3
