import importlib.util
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest

from killscreen.dkong_rivet_route import (
    FREE_WAIT,
    GAP_COST,
    MOVES,
    NARROW,
    PARTLY_SLOTS,
    RIVET_BIT,
    WAIT_COST,
    WIDE,
    RivetScreen,
    Waited,
    floor_cost,
    frames_left,
    guard,
    next_move,
    on_rivets,
    plain_walk,
    rivet_reward,
    walk,
)
from killscreen.dkong_route import PLAYING
from killscreen.env import resolve_game

GAME = resolve_game("dkong")
ALL = tuple(range(8))


def _state(x, y, rivets=ALL, fires=(), **fields):
    state = dict.fromkeys(GAME.state_keys(), 0)
    state |= {"mario_alive": 1, "step": PLAYING, "lives": 3, "level": 1, "screen": 4}
    state |= {"mario_x": x, "mario_y": y, "rivets_left": len(rivets)}
    state |= {f"rivet_{i}_present": 1 for i in rivets}
    for i, (fire_x, fire_y) in enumerate(fires):
        state |= {f"fireball_{i}_status": 1, f"fireball_{i}_x": fire_x, f"fireball_{i}_y": fire_y}
    return state | fields


def test_moves_are_the_games_actions_in_order():
    assert list(MOVES) == GAME.action_names()


def test_the_way_is_the_walk_over_the_last_rivet():
    last = 1 << RIVET_BIT[1, 75]
    # Nine pixels to x 74 and two over the rivet, at 1.5 frames each.
    assert floor_cost(1, 65, last) == 11 * 1.5
    # Up from the bottom floor at the ladder at x 35 (40 px at 2.5 frames), then on.
    assert floor_cost(0, 27, last) == 100 + (75 - 27 + 1) * 1.5
    assert frames_left(_state(65, 200, rivets=())) == 0


def test_a_gap_on_the_way_costs_a_jump():
    only = 1 << RIVET_BIT[2, 179]
    beyond, before = floor_cost(2, 76, only), floor_cost(2, 74, only)
    assert before == beyond + 2 * 1.5 + GAP_COST


def test_a_rivet_mario_stands_on_goes_as_he_steps_off():
    both = 1 << RIVET_BIT[1, 75] | 1 << RIVET_BIT[1, 179]
    assert floor_cost(1, 75, both) == floor_cost(1, 76, 1 << RIVET_BIT[1, 179])
    assert floor_cost(1, 75, 1 << RIVET_BIT[1, 75]) == 0


@pytest.mark.parametrize(
    ("state", "move"),
    [
        (_state(100, 160, rivets=[RIVET_BIT[2, 179]]), "right"),
        (_state(100, 160, rivets=[RIVET_BIT[2, 75]]), "left"),
        (_state(50, 160, rivets=[RIVET_BIT[2, 179]]), "right"),
        (_state(60, 160, rivets=[RIVET_BIT[2, 179]]), "jump_right"),
        (_state(163, 200, rivets=[RIVET_BIT[2, 179]]), "up"),
        (_state(43, 160, rivets=[RIVET_BIT[1, 75]]), "left"),
        (_state(35, 160, rivets=[RIVET_BIT[1, 75]]), "down"),
        (_state(163, 180, rivets=[RIVET_BIT[2, 179]], mario_on_ladder=1), "up"),
        (_state(163, 180, rivets=[RIVET_BIT[1, 179]], mario_on_ladder=1), "down"),
        (_state(100, 160, rivets=[RIVET_BIT[2, 179]], mario_jumping=1), "noop"),
        (_state(28, 160, rivets=[RIVET_BIT[1, 75]]), "right"),
        (_state(128, 80), "noop"),
    ],
    ids=[
        "to a rivet",
        "to one on the left",
        "toward a gap",
        "over a gap",
        "up a ladder",
        "to a ladder",
        "down a ladder",
        "on up",
        "back down",
        "in the air",
        "off the floor end",
        "at Kong's feet",
    ],
)
def test_next_move_follows_the_way(state, move):
    assert next_move(state) == move


def test_next_move_takes_the_rivet_asked_for_first():
    state = _state(100, 160, rivets=[RIVET_BIT[2, 75], RIVET_BIT[2, 179]])
    assert next_move(state, goal=RIVET_BIT[2, 75]) == "left"
    assert next_move(state, goal=RIVET_BIT[2, 179]) == "right"
    # One that is gone is no goal.
    assert next_move(state, goal=RIVET_BIT[1, 75]) == next_move(state)


def test_a_jump_carries_mario_onto_a_ladder_beside_a_gap():
    # The ladder up at x 83 on floor 3 stands 8 px from the gap at 75.
    state = _state(104, 120, rivets=[RIVET_BIT[4, 75]])
    assert next_move(state) == "jump_left"
    with_rivet = _state(104, 120, rivets=[RIVET_BIT[4, 75], RIVET_BIT[3, 75]])
    assert next_move(with_rivet) == "left"


@pytest.mark.parametrize(
    ("x", "rivets", "move"),
    [(100, ALL, "left"), (150, ALL, "right"), (100, (), "right"), (127, (), "noop")],
)
def test_with_a_hammer_mario_stays_on_his_stretch_of_floor(x, rivets, move):
    state = _state(x, 160, rivets=rivets, mario_hammer=1)
    # frames_left is not asked, as he can neither climb nor jump.
    assert next_move(state) == move


GAP = [i for i in ALL if i != RIVET_BIT[2, 75]]


@pytest.mark.parametrize(
    ("move", "state", "margin", "kept"),
    [
        ("right", _state(66, 160, GAP), NARROW, "right"),
        ("right", _state(67, 160, GAP), NARROW, "jump_right"),
        ("left", _state(83, 160, GAP), NARROW, "jump_left"),
        ("left", _state(70, 160, GAP), NARROW, "left"),
        ("right", _state(58, 160, GAP), WIDE, "jump_right"),
        ("right", _state(57, 160, GAP), WIDE, "right"),
        ("jump_right", _state(58, 160, GAP), NARROW, "jump_right"),
        ("jump_right", _state(57, 160, GAP), NARROW, "noop"),
        ("jump_right", _state(43, 160, GAP), NARROW, "noop"),
        ("jump_right", _state(42, 160, GAP), NARROW, "jump_right"),
        ("right", _state(67, 160), NARROW, "right"),
        ("right", _state(67, 160, GAP, mario_hammer=1), NARROW, "noop"),
        ("right", _state(66, 160, GAP, mario_hammer=1), NARROW, "right"),
        ("up", _state(67, 160, GAP), NARROW, "up"),
    ],
)
def test_guard_keeps_mario_out_of_gaps(move, state, margin, kept):
    assert guard(move, state, None, "noop", margin) == kept


@pytest.mark.parametrize(
    ("move", "x", "y", "kept"),
    [
        ("right", 220, 160, "right"),
        ("right", 221, 160, "noop"),
        ("left", 33, 160, "noop"),
        ("jump_right", 202, 160, "jump_right"),
        ("jump_right", 203, 160, "noop"),
        # The two lowest floors end at walls.
        ("right", 233, 200, "right"),
        ("jump_right", 233, 240, "jump_right"),
    ],
)
def test_guard_keeps_mario_off_the_floor_ends(move, x, y, kept):
    assert guard(move, _state(x, y), None, "noop", NARROW) == kept


@pytest.mark.parametrize(
    ("move", "x", "y", "kept"),
    [
        ("right", 94, 80, "right"),
        ("right", 95, 80, "noop"),
        ("left", 95, 80, "left"),
        ("left", 161, 80, "noop"),
        ("jump_right", 74, 80, "noop"),
        ("jump_right", 73, 80, "jump_right"),
        ("jump_left", 182, 80, "noop"),
        ("right", 95, 120, "right"),
    ],
)
def test_guard_keeps_mario_off_kong(move, x, y, kept):
    assert guard(move, _state(x, y), None, "noop", NARROW) == kept


def test_guard_lets_go_of_the_jump_button_before_the_next_jump():
    state = _state(100, 160)
    assert guard("jump_right", state, None, "jump_left", NARROW) == "noop"
    assert guard("jump", state, None, "jump", NARROW) == "noop"
    assert guard("right", state, None, "jump", NARROW) == "right"
    # A walk that the guard turned into a jump needs a fresh press too.
    assert guard("right", _state(70, 160, GAP), None, "jump_right", NARROW) == "noop"


def test_guard_turns_back_over_a_rivet_only_in_a_jump():
    on_it, came_from_right = _state(75, 160), _state(77, 160)
    assert guard("right", on_it, came_from_right, "left", NARROW) == "jump_right"
    assert guard("left", on_it, came_from_right, "left", NARROW) == "left"
    assert guard("right", on_it, None, "left", NARROW) == "right"


@pytest.mark.parametrize("where", ["mario_on_ladder", "mario_jumping"])
def test_guard_leaves_ladders_and_jumps_alone(where):
    state = _state(70, 150, GAP, **{where: 1})
    assert guard("jump_right", state, None, "jump", NARROW) == "jump_right"


RIGHT = [RIVET_BIT[2, 179]]


@pytest.mark.parametrize(
    ("style", "fire", "move"),
    [
        (("on", 0), (120, 158), "right"),
        (("jump", 26), (120, 158), "jump_right"),
        (("jump", 26), (127, 158), "right"),
        (("jump", 26), (120, 140), "right"),
        # Over this one he would come down in the gap at x 75, so he runs.
        (("jump", 26), (80, 158), "right"),
        (("wait", 36), (130, 158), "noop"),
        (("wait", 36), (80, 158), "right"),
        (("flee", 36), (130, 158), "left"),
        (("flee", 36), (80, 158), "right"),
    ],
)
def test_walk_minds_fireballs_on_its_floor_as_told(style, fire, move):
    assert walk(_state(100, 160, RIGHT, [fire]), None, style, None) == move


def test_walk_leaves_a_mario_in_the_air_alone():
    state = _state(100, 160, RIGHT, [(120, 158)], mario_jumping=1)
    assert walk(state, None, ("jump", 26), None) == "noop"


def test_walk_jumps_a_fireball_behind_him_too():
    state = _state(140, 160, RIGHT, [(120, 158)])
    assert walk(state, None, ("jump", 26), None) == "jump_left"


def test_walk_does_not_jump_a_fireball_that_moves_away():
    before = _state(100, 160, RIGHT, [(115, 158)])
    assert walk(_state(100, 160, RIGHT, [(120, 158)]), before, ("jump", 26), None) == "right"


def test_walk_runs_from_a_fireball_with_no_room_to_jump_it():
    # The floor ends at x 226.
    state = _state(210, 160, RIGHT, [(220, 158)])
    assert walk(state, None, ("jump", 26), None) == "left"


def test_walk_backs_off_a_ladder_with_a_fireball_ahead():
    climbing = {"mario_on_ladder": 1}
    up = _state(163, 180, RIGHT, [(165, 160)], **climbing)
    assert walk(up, None, ("jump", 26), None) == "down"
    assert walk(up, None, ("on", 0), None) == "up"
    down = _state(163, 180, [RIVET_BIT[1, 179]], [(165, 198)], **climbing)
    assert walk(down, None, ("jump", 26), None) == "up"


def test_walk_holds_a_jump_over_a_gap_that_a_fireball_waits_behind():
    state = _state(60, 160, RIGHT, [(100, 158)])
    assert next_move(state) == "jump_right"
    assert walk(state, None, ("jump", 26), None) == "noop"


def test_plain_walk_is_the_walk_under_the_guard_rules():
    state = _state(100, 160, RIGHT, [(120, 158)])
    assert plain_walk(state, None, "noop") == "jump_right"
    assert plain_walk(state, None, "jump") == "noop"


@pytest.mark.parametrize(
    "change",
    [{"screen": 1}, {"step": 0x0D}, {"mario_alive": 0}, {"rivets_left": 0}],
)
def test_mario_is_in_play_only_on_the_rivets_and_alive(change):
    assert on_rivets(_state(100, 240))
    assert not on_rivets(_state(100, 240) | change)


START = _state(100, 200, [RIVET_BIT[1, 179]])


@pytest.mark.parametrize(
    ("change", "reward", "over"),
    [
        ({"mario_x": 110}, 10 * 15 / 1500, False),
        ({"mario_x": 90}, -10 * 15 / 1500, False),
        # Between Kong's feet there is no way on: the distance paid for stops at 4000.
        ({"mario_x": 128, "mario_y": 80}, 10 * (80 * 1.5 - 4000) / 1500, False),
        ({"mario_alive": 0}, -5, True),
        ({"step": 0x0D}, -5, True),
        ({"lives": 2}, -5, True),
        ({"rivets_left": 0}, 10 + 10 * 80 * 1.5 / 1500, True),
        ({"level": 2, "step": 0}, 10 + 10 * 80 * 1.5 / 1500, True),
    ],
)
def test_a_step_is_paid_for_progress_a_lost_life_or_a_clear(change, reward, over):
    assert rivet_reward(START, START | change) == (pytest.approx(reward), over)


class _Env(gym.Env):
    """Plays the given states; a reset gives the start state and records its options."""

    observation_space = gym.spaces.Discrete(9)
    action_space = gym.spaces.Discrete(8)

    def __init__(self, *states, terminated=False):
        self.states, self.terminated = list(states), terminated
        self.last_state = START
        self.resets, self.saved, self.added = [], [], []
        self._bridge = SimpleNamespace(
            save_state=self._save, add_state=lambda *state: self.added.append(state)
        )

    def _save(self, name):
        if not name.startswith("ring"):
            self.saved.append(name)

    def reset(self, *, seed=None, options=None):
        self.resets.append(options)
        self.last_state = START
        return 0, {}

    def step(self, action):
        self.last_state = self.states.pop(0)
        return 7, 99.0, self.terminated and not self.states, False, {"lives": 3}


def _screen(*states, partly=0.0, starts=(), start_prob=0.0, terminated=False):
    env = _Env(*states, terminated=terminated)
    kw = {"partly": partly, "starts": starts, "start_prob": start_prob}
    screen = RivetScreen(env, arrivals=["a.sta", "b.sta"], **kw)
    env.resets.clear()  # it looked at every file once
    return screen, env


def test_an_episode_starts_at_an_arrival_after_up_to_30_frames():
    screen, env = _screen()
    assert env.added == [("arrival0", "a.sta"), ("arrival1", "b.sta")]
    screen.reset(seed=1)
    for _ in range(300):
        screen.reset()
    assert {start["state"] for start in env.resets} == {"arrival0", "arrival1"}
    assert {start["frames"] for start in env.resets} == set(range(1, 32))
    again, env2 = _screen()
    again.reset(seed=1)
    assert env2.resets == env.resets[:1]


def test_the_wrapper_replaces_the_reward_and_ends_with_the_clear():
    screen, env = _screen(START | {"mario_x": 110}, START | {"rivets_left": 0})
    screen.reset(seed=1)
    info = {"lives": 3, "cleared": 0, "practice_start": 0}
    assert screen.step(0) == (7, pytest.approx(0.1), False, False, info)
    assert screen.step(0)[1:3] == (pytest.approx(10 + 10 * 70 * 1.5 / 1500), True)
    screen.reset()
    assert len(env.resets) == 2


def test_after_a_death_the_game_plays_on_to_the_next_life():
    dying, life = START | {"mario_alive": 0}, START | {"lives": 2, "mario_x": 63}
    screen, env = _screen(dying, dying, dying | {"lives": 2}, life)
    screen.reset(seed=1)
    assert screen.step(0)[1:3] == (-5, True)
    assert screen.reset() == (7, {"lives": 3, "cleared": 0, "practice_start": 0})
    assert env.last_state is life and len(env.resets) == 1
    # The next reset is no longer after a death.
    screen.reset()
    assert len(env.resets) == 2


def test_after_the_last_life_a_new_arrival_is_loaded():
    dying = START | {"mario_alive": 0, "lives": 1}
    screen, env = _screen(dying, dying | {"lives": 0}, terminated=True)
    screen.reset(seed=1)
    assert screen.step(0)[2]
    screen.reset()
    assert len(env.resets) == 2


def test_a_death_that_ends_the_game_is_not_played_on():
    screen, env = _screen(START | {"mario_alive": 0, "lives": 0}, terminated=True)
    screen.reset(seed=1)
    assert screen.step(0)[1:3] == (-5, True)
    screen.reset()
    assert len(env.resets) == 2 and not screen.died


def test_a_seeded_reset_does_not_play_on():
    dying = START | {"mario_alive": 0}
    screen, env = _screen(dying)
    screen.reset(seed=1)
    screen.step(0)
    screen.reset(seed=2)
    assert len(env.resets) == 2


def test_a_start_with_mario_not_in_play_is_drawn_again(monkeypatch):
    screen, env = _screen()
    states = iter([START | {"mario_alive": 0}, START])
    reset = env.reset

    def draw(**kw):
        got = reset(**kw)
        env.last_state = next(states)
        return got

    monkeypatch.setattr(env, "reset", draw)
    screen.reset(seed=1)
    assert len(env.resets) == 2


def test_states_with_some_rivets_taken_are_kept_and_started_from():
    seven = START | {"rivets_left": 7}
    six = START | {"rivets_left": 6}
    screen, env = _screen(*[seven, six] * (PARTLY_SLOTS + 1), partly=1.0)
    screen.reset(seed=1)
    assert env.resets[0]["state"].startswith("arrival")
    for _ in range(PARTLY_SLOTS + 1):
        env.last_state = START | {"rivets_left": 8}
        screen.step(0)
        screen.step(0)
    slots = [*range(PARTLY_SLOTS), 0]
    assert env.saved == [f"partly1_{left}_{slot}" for slot in slots for left in (7, 6)]
    for _ in range(200):
        screen.reset()
    started = env.resets[1:]
    assert {start["state"] for start in started} == set(env.saved)
    assert all(start["frames"] == 1 for start in started)


def test_episodes_say_how_they_started_and_ended():
    screen, env = _screen(START | {"rivets_left": 7}, START | {"rivets_left": 0}, partly=1.0)
    assert screen.reset(seed=1)[1]["practice_start"] == 0
    env.last_state = START | {"rivets_left": 8}
    screen.step(0)
    assert screen.reset()[1]["practice_start"] == 1
    assert screen.step(0)[4] == {"lives": 3, "cleared": 1, "practice_start": 1}


def test_waiting_is_charged_after_a_while_also_while_walking_about():
    there = START | {"mario_x": START["mario_x"] + 5}
    screen, _ = _screen(*[there, START] * FREE_WAIT)
    screen.reset(seed=1)
    paid = [screen.step(0)[1] for _ in range(FREE_WAIT + 2)]
    assert sum(paid[:FREE_WAIT]) == pytest.approx(0)
    assert sum(paid[FREE_WAIT:]) == pytest.approx(-2 * WAIT_COST)


def test_the_wait_ends_with_progress_or_a_rivet_and_stands_still_with_a_hammer():
    last = [RIVET_BIT[2, 179]]
    waited = Waited(_state(100, 160, last))
    assert [waited.observe(_state(x, 160, last)) for x in (100, 90, 106, 107)] == [1, 2, 3, 0]
    assert waited.observe(_state(100, 160, last)) == 1
    assert waited.observe(_state(100, 160, last, mario_hammer=1)) == 1
    two = Waited(_state(100, 160, [*last, 0]))
    two.observe(_state(100, 160, [*last, 0]))
    assert two.observe(_state(100, 160, [0])) == 0
    # A rivet taken counts, though the way is only 1.5 frames shorter for it.
    took = Waited(_state(178, 160, [*last, 0]))
    took.observe(_state(178, 160, [*last, 0]))
    assert took.observe(_state(181, 160, [0])) == 0


def test_some_episodes_start_near_a_death_and_end_with_it():
    dying = START | {"mario_alive": 0}
    screen, env = _screen(dying, starts=["c.sta"], start_prob=1.0)
    assert env.added[-1] == ("start0", "c.sta")
    assert screen.reset(seed=1)[1]["practice_start"] == 1
    assert env.resets == [{"state": "start0", "frames": 1}]
    assert screen.step(0)[1:3] == (-5, True)
    screen.reset()
    assert len(env.resets) == 2


def test_without_files_near_deaths_no_episode_starts_there():
    screen, env = _screen(START | {"rivets_left": 7}, partly=0.0, start_prob=1.0)
    screen.reset(seed=1)
    env.last_state = START | {"rivets_left": 8}
    screen.step(0)
    assert [screen.reset()[1]["practice_start"] for _ in range(20)] == [0] * 20


def test_a_start_near_a_death_keeps_no_states_of_its_own():
    dying = START | {"mario_alive": 0, "lives": 0}
    screen, _ = _screen(*[START] * 30, dying, starts=["c.sta"], start_prob=1.0)
    screen.reset(seed=1)
    for _ in range(31):
        screen.step(0)
    assert screen.died is False and screen.own == 0


def test_states_saved_before_a_death_become_starts(tmp_path):
    dying = START | {"mario_alive": 0, "lives": 0}
    screen, env = _screen(*[START] * 80, dying, starts=["c.sta"], terminated=True)
    env._bridge._state_path = lambda name: tmp_path / name
    env._bridge.save_state = lambda name: (tmp_path / name).write_text(str(screen.steps))
    screen.reset(seed=1)
    for _ in range(81):
        screen.step(0)
    assert 15 <= 80 - int((tmp_path / "own0").read_text()) <= 60
    screen.start_prob = 1.0
    for _ in range(40):
        screen.reset()
    assert {start["state"] for start in env.resets[1:]} == {"own0", "start0"}


def test_the_life_after_a_practice_start_is_not_one():
    dying, life = START | {"mario_alive": 0}, START | {"lives": 2, "mario_x": 63}
    screen, env = _screen(START | {"rivets_left": 7}, dying, dying | {"lives": 2}, life, partly=1.0)
    screen.reset(seed=1)
    env.last_state = START | {"rivets_left": 8}
    screen.step(0)
    assert screen.reset()[1]["practice_start"] == 1
    assert screen.step(0)[2]
    assert screen.reset()[1]["practice_start"] == 0 and env.last_state is life
    assert screen.group == ("arrival", (1, 1))


def test_starts_near_deaths_leave_the_partly_cleared_their_share_of_the_rest():
    screen, env = _screen(START | {"rivets_left": 7}, partly=0.5, starts=["c.sta"], start_prob=0.5)
    screen.reset(seed=1)
    env.last_state = START | {"rivets_left": 8}
    screen.step(0)
    for _ in range(400):
        screen.reset()
    kinds = [start["state"].rstrip("0123456789_") for start in env.resets[1:]]
    assert 160 < kinds.count("start") < 240
    assert 60 < kinds.count("partly") < 140 and 60 < kinds.count("arrival") < 140


def test_the_states_kept_are_from_15_to_60_steps_before_the_lost_life(tmp_path):
    dying = START | {"mario_alive": 0, "lives": 0}
    leads = set()
    for seed in range(60):
        screen, env = _screen(*[START] * 80, dying, starts=["c.sta"], terminated=True)
        env._bridge._state_path = lambda name: tmp_path / name
        env._bridge.save_state = lambda name, s=screen: (tmp_path / name).write_text(str(s.steps))
        screen.reset(seed=seed)
        for _ in range(81):
            screen.step(0)
        leads.add(80 - int((tmp_path / "own0").read_text()))
    assert leads == set(range(15, 61, 5))


def test_a_life_keeps_no_state_of_the_episode_before_it(tmp_path):
    dying = START | {"mario_alive": 0, "lives": 0}
    screen, env = _screen(*[START] * 30, START | {"rivets_left": 0}, *[START] * 10, dying)
    env._bridge._state_path = lambda name: tmp_path / name
    env._bridge.save_state = lambda name: (tmp_path / name).write_text("")
    screen.reset(seed=1)
    for _ in range(31):
        screen.step(0)
    screen.reset()
    for _ in range(11):
        over = screen.step(0)[2]
    assert over and screen.own == 0 and not (tmp_path / "own0").exists()


def test_the_41st_state_kept_takes_the_place_of_the_first(tmp_path):
    screen, env = _screen(starts=["c.sta"])
    env._bridge._state_path = lambda name: tmp_path / name
    for step in range(RivetScreen.KEPT + 1):
        (tmp_path / "ring0").write_text(str(step))
        screen.ring.append((0, 0))
        screen.steps = 21
        screen._keep()
    assert screen.own == RivetScreen.KEPT + 1
    assert (tmp_path / "own0").read_text() == str(RivetScreen.KEPT)
    assert len(list(tmp_path.glob("own*"))) == RivetScreen.KEPT


def test_no_state_is_kept_of_a_clear():
    screen, env = _screen(START | {"rivets_left": 0})
    screen.reset(seed=1)
    screen.step(0)
    assert env.saved == [] and not screen.saved


def _two_levels(partly=0.0):
    """Arrivals of levels 2 and 3, each start in play on its own level."""
    env = _Env()
    reset, levels = env.reset, {"arrival0": 2, "arrival1": 3}

    def start(**kw):
        got = reset(**kw)
        env.last_state = START | {"level": levels[env.resets[-1]["state"]]}
        return got

    env.reset = start
    screen = RivetScreen(env, arrivals=["a", "b"], partly=partly, starts=[], start_prob=0.0)
    env.resets.clear()
    return screen, env


def test_starts_are_drawn_more_from_the_group_that_loses_more_lives():
    screen, env = _two_levels()
    screen.reset(seed=1)
    screen.failing = {("arrival", (2, 1)): 0.0, ("arrival", (3, 1)): 0.9}
    env.resets.clear()
    for _ in range(1000):
        screen.reset()
    seen = [start["state"] for start in env.resets]
    # The floor keeps the group that loses none: 0.1 against 0.9.
    assert 70 < seen.count("arrival0") < 130


def test_a_group_counts_the_lives_lost_from_it():
    screen, env = _two_levels()
    screen.reset(seed=1)
    level = env.last_state["level"]
    group = ("arrival", (level, 1))
    env.states = [env.last_state | {"mario_alive": 0, "lives": 0}]
    screen.step(0)
    assert screen.failing == {group: pytest.approx(0.55)}
    env.last_state = START | {"level": level}
    screen.group = group
    env.states = [env.last_state | {"rivets_left": 0}]
    screen.step(0)
    assert screen.failing == {group: pytest.approx(0.495)}


def test_a_step_that_ends_nothing_counts_for_no_group():
    screen, env = _two_levels()
    screen.reset(seed=1)
    env.states = [env.last_state | {"mario_x": 110}]
    assert not screen.step(0)[2]
    assert screen.failing == {}


def test_a_life_lost_from_the_envs_own_start_counts_for_no_group():
    dying = START | {"mario_alive": 0, "lives": 0}
    screen, env = _screen(dying, starts=["c.sta"], start_prob=1.0)
    screen.own = 1
    screen.reset(seed=1)
    for kind in ("start", "own"):
        while not env.resets[-1]["state"].startswith(kind):
            screen.reset()
    assert screen.step(0)[2]
    assert screen.failing == {}


def _save_arrivals(monkeypatch, states, view):
    """Runs save_arrivals.save on a game that goes through `states`, with a checkpoint of
    `view`; returns its result and what the bridge was asked."""
    pytest.importorskip("torch")
    path = Path(__file__).resolve().parents[1] / "scripts" / "save_arrivals.py"
    spec = importlib.util.spec_from_file_location("save_arrivals", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    asked = []

    class Env:
        def __init__(self, game, obs_mode):
            assert obs_mode == view
            self.at = 0
            self._bridge = SimpleNamespace(
                save_state=lambda name: asked.append(("save", name)),
                keep_state=lambda name, path: asked.append(("keep", name, path)),
            )

        @property
        def last_state(self):
            return states[self.at]

        def reset(self, seed):
            return 0, {}

        def step(self, action):
            self.at += 1
            return 0, 0.0, self.at == len(states) - 1, False, {}

        def close(self):
            asked.append("closed")

    monkeypatch.setattr(module, "KillscreenEnv", Env)
    monkeypatch.setattr("killscreen.ppo.load_checkpoint", lambda path: (None, {"obs_mode": view}))
    monkeypatch.setattr("killscreen.ppo.greedy_action", lambda model, obs: 2)
    result = module.save(5, game="dkong", policy=Path("a.pt"), out=Path("out"), max_steps=9)
    return result, asked


BARRELS = _state(100, 240, screen=1)


def test_the_machine_is_saved_where_the_rivets_start(monkeypatch):
    states = [BARRELS, BARRELS, START | {"lives": 2}, START]
    result, asked = _save_arrivals(monkeypatch, states, "dkong")
    assert result == {"seed": 5, "arrived": True, "steps": 2, "lives": 2}
    assert asked == [("save", "arrival"), ("keep", "arrival", Path("out/5.sta")), "closed"]


def test_a_game_that_ends_on_the_barrels_saves_nothing(monkeypatch):
    result, asked = _save_arrivals(monkeypatch, [BARRELS, BARRELS, BARRELS], "dkong+rivets")
    assert result == {"seed": 5, "arrived": False}
    assert asked == ["closed"]


def test_a_rivet_net_alone_cannot_play_to_the_rivets(monkeypatch):
    with pytest.raises(ValueError, match="plays from rivets, not a barrel view"):
        _save_arrivals(monkeypatch, [BARRELS], "rivets")
