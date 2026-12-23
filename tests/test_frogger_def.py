import os
from pathlib import Path

import pytest

from killscreen.env import KillscreenEnv
from killscreen.frogger_view import FROG, HOPPING, WAITING
from killscreen.game import load_game

FROGGER_TOML = Path(__file__).resolve().parents[1] / "games" / "frogger.toml"

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


def test_frogger_definition_loads():
    game = load_game(FROGGER_TOML)
    assert game.mame_set == "frogger"
    assert game.screen_rotation == 90
    assert game.action_names() == ["noop", "up", "down", "left", "right"]
    assert (game.done[0].field, game.done[0].value) == ("lives", 0)
    keys = set(game.state_keys())
    for expected in ("time_left", "homes_filled", "bay_visitor", "bay_crocodile", "pairs_under"):
        assert expected in keys
    for expected in ("river_crocodile", "lady_x", "otter_left", "snake_1_x", "home_4_filled"):
        assert expected in keys


def test_frogger_lives_count_the_frog_in_play():
    lives = load_game(FROGGER_TOML).ram["lives"]
    assert lives.read_specs() == [(0x83E5, 1), (0x83FE, 1)]
    assert lives.decode([2, 1]) == 3  # the first frog, two more on the screen
    assert lives.decode([0, 1]) == 1  # the last frog is still in play
    assert lives.decode([0, 0]) == 0


def test_frogger_lane_lists_do_not_overlap():
    # The bytes between the lists hold unrelated flags.
    game = load_game(FROGGER_TOML)
    reads = game.read_specs()[0]
    addresses = [address for address, _ in reads if 0x8100 <= address < 0x8163]
    assert len(addresses) == len(set(addresses))
    assert game.ram["log_top_count"].address + 1 == game.ram["log_top_0_x"].address
    assert game.ram["car_count"].address + 5 == game.ram["car_4_x"].address


@pytest.fixture(scope="module")
def env():
    # Five frames a step, so that a hop is one step with the stick and one without.
    e = KillscreenEnv("frogger", frame_skip=5, sticky_action_prob=0.0, start_delay_max_frames=0)
    yield e
    e.close()


def _step(env, action):
    return env.step(env.game.action_names().index(action))


def _hop(env, action):
    reward = _step(env, action)[1]
    _, more, _, _, info = _step(env, "noop")
    return reward + more, info


@needs_roms
def test_frogger_frog_crosses_to_a_home_bay(env):
    _, info = env.reset(seed=0)
    state = env.last_state
    assert (info["lives"], info["score"], info["level_display"]) == (3, 0, 1)
    assert (state["frog_x"], state["frog_y"], state["time_left"]) == (128, 0xE0, 60)
    assert (state["log_top_count"], state["pairs_count"], state["car_count"]) == (3, 4, 3)

    route = "up right up up left up up up left left up up up up up right".split()
    rows = []
    for action in route:
        reward, info = _hop(env, action)
        rows.append(env.last_state["frog_y"])
        # The middle strip is the one row that pays nothing.
        assert reward == (10.0 if action == "up" and rows[-1] != 0x80 else 0.0)
    assert rows[-2:] == [0x30, 0x30]
    assert (info["score"], info["lives"]) == (100, 3)

    reward, info = _hop(env, "up")
    state = env.last_state
    assert reward == 50.0 + 10 * 55  # the frog, and the time it had left
    assert (state["homes_filled"], state["home_2_filled"]) == (1, 1)
    assert (state["frog_y"], state["time_left"], info["lives"]) == (0xE0, 60, 3)


@needs_roms
def test_frogger_holding_the_stick_hops_once(env):
    env.reset(seed=0)
    for _ in range(4):
        _step(env, "left")
    assert (env.last_state["frog_x"], env.last_state["held_left"]) == (112, 1)
    _step(env, "noop")
    assert env.last_state["held_left"] == 0
    _hop(env, "left")
    assert env.last_state["frog_x"] == 96


@needs_roms
def test_frogger_lanes_move_at_their_speed(env):
    env.reset(seed=0)
    before = env.last_state
    for _ in range(12):  # 60 frames: a whole number of pixels at every speed
        _step(env, "noop")
    after = env.last_state
    lanes = ["log_top", "pairs", "log_long", "log_short", "threes", None]
    lanes += ["truck", "racer", "sedan", "tractor", "car"]
    left = {"pairs", "threes", "truck", "sedan", "car"}
    for i, lane in enumerate(lanes):
        if lane is None:
            continue
        rate, slow = before[f"lane_{i}_rate"], before[f"lane_{i}_slow"]
        assert (after[f"lane_{i}_rate"], after[f"lane_{i}_slow"]) == (rate, slow)
        moved = 60 // rate if slow else 60 * rate
        for n in range(before[f"{lane}_count"]):
            x = before[f"{lane}_{n}_x"] + (-moved if lane in left else moved)
            assert after[f"{lane}_{n}_x"] == x % 256


@needs_roms
def test_frogger_plays_the_last_frog_and_then_ends(env):
    for _ in range(2):  # the second game starts from a reset after a game over
        env.reset(seed=0)
        lives, last_frog_steps = [3], 0
        for _ in range(1500):
            _, reward, terminated, _, info = _step(env, "noop")
            if info["lives"] != lives[-1]:
                lives.append(info["lives"])
                assert reward == -500.0
            if lives[-1] == 1 and not env.last_state["dying"]:
                last_frog_steps += 1
            if terminated:
                break
        assert terminated
        assert lives == [3, 2, 1, 0]
        assert last_frog_steps > 380  # its 60 units of time, 1,920 frames
        assert env.last_state["game_state"] == 0


@pytest.fixture(scope="module")
def hop_env():
    e = KillscreenEnv(
        "frogger",
        obs_mode="frogger",
        frame_skip=5,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        until_ready=True,
    )
    yield e
    e.close()


def test_until_ready_needs_ready_conditions():
    with pytest.raises(ValueError, match=r"no \[\[ready\]\] conditions"):
        KillscreenEnv("pacman", until_ready=True)


@needs_roms
def test_until_ready_makes_a_step_of_each_hop(hop_env):
    hop_env.reset(seed=0)
    assert hop_env.step_states == [] and hop_env.game.is_ready(hop_env.last_state)
    route = "up right up up left up up up left left up up up up up right".split()
    for action in route:
        obs, reward, _, _, _ = _step(hop_env, action)
        assert hop_env.observation_space.contains(obs) and obs.any()
        assert len(hop_env.step_states) == 2 and hop_env.step_states[-1] == hop_env.last_state
    assert hop_env.last_state["frog_y"] == 0x30
    _step(hop_env, "noop")
    assert len(hop_env.step_states) == 1
    # The bay: one step until the next frog can hop, which pays for the frog and its time.
    _, reward, _, _, info = _step(hop_env, "up")
    state = hop_env.last_state
    assert reward > 500 and state["homes_filled"] == 1 and hop_env.game.is_ready(state)
    assert (state["frog_x"], state["frog_y"]) == (128, 0xE0)
    _step(hop_env, "left")
    assert (hop_env.last_state["frog_x"], hop_env.last_state["frog_y"]) == (112, 0xE0)


@needs_roms
def test_until_ready_steps_over_a_death(hop_env):
    _, info = hop_env.reset(seed=0)
    for _ in range(40):
        _, reward, over, _, info = _step(hop_env, "up")
        if info["lives"] == 2:
            break
    assert info["lives"] == 2 and not over and reward <= -490
    assert any(state["dying"] for state in hop_env.step_states)
    assert hop_env.last_state["frog_y"] == 0xE0 and hop_env.game.is_ready(hop_env.last_state)


class Draws:
    """In place of the env's generator: the listed draws are sticky actions, the rest are not."""

    def __init__(self, *sticky):
        self.sticky = list(sticky)

    def random(self):
        return 0.0 if self.sticky and self.sticky.pop(0) else 1.0


@needs_roms
def test_until_ready_repeats_a_sticky_action_in_the_extra_steps(hop_env, monkeypatch):
    hop_env.reset(seed=0)
    monkeypatch.setattr(hop_env, "sticky_action_prob", 0.25)
    monkeypatch.setattr(hop_env, "np_random", Draws(False, True))
    left = hop_env.game.action_names().index("left")
    can_left = FROG + WAITING + 2 * HOPPING
    # The second half of the hop repeats "left", so the stick is still held when it ends.
    obs = _step(hop_env, "left")[0]
    assert hop_env._last_action == left and hop_env.last_state["frog_x"] == 112
    assert obs[can_left] == 0
    obs = _step(hop_env, "left")[0]
    assert hop_env.last_state["frog_x"] == 112 and len(hop_env.step_states) == 2
    assert hop_env._last_action == 0 and obs[can_left] == 1
    _step(hop_env, "left")
    assert hop_env.last_state["frog_x"] == 96


@needs_roms
def test_until_ready_counts_decisions_and_ends_with_the_game(hop_env, monkeypatch):
    monkeypatch.setattr(hop_env, "max_episode_steps", 3)
    hop_env.reset(seed=0)
    assert [_step(hop_env, "left")[3] for _ in range(3)] == [False, False, True]
    assert len(hop_env.step_states) == 2
    monkeypatch.setattr(hop_env, "max_episode_steps", None)
    hop_env.reset(seed=0)
    assert hop_env.step_states == []
    total = 0.0
    for _ in range(150):
        _, reward, over, _, info = _step(hop_env, "up")
        total += reward
        if over:
            break
    # The last frog's death and the game over are one step, which ends before any frog is ready.
    assert over and info["lives"] == 0 and len(hop_env.step_states) > 1
    assert not hop_env.game.is_ready(hop_env.last_state)
    assert total == info["score"] - 3 * 500


@needs_roms
def test_until_ready_stops_when_the_game_does_not_get_ready(hop_env, monkeypatch):
    hop_env.reset(seed=0)
    monkeypatch.setattr("killscreen.env.READY_LIMIT", 5)
    with pytest.raises(RuntimeError, match="not ready after 5 frames"):
        _step(hop_env, "left")
