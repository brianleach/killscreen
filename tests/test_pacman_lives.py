from pathlib import Path

import gymnasium as gym
import pytest

from killscreen.pacman_lives import PacmanLives

LIVE = {"level_substate": 3, "death_flag": 0, "lives": 3, "level": 0}
START = LIVE | {"dots_eaten": 0, "dots_remaining": 100}
EATEN = LIVE | {"dots_eaten": 20, "dots_remaining": 80}
DEAD = EATEN | {"death_flag": 1}
LAST_DOT = LIVE | {"dots_eaten": 99, "dots_remaining": 1}
CLEAR = LIVE | {"dots_eaten": 100, "dots_remaining": 0}


class _Bridge:
    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def _state_path(self, name):
        return self.folder / f"{name}.sta"

    def save_state(self, name):
        self._state_path(name).write_text(name)


class _Games(gym.Env):
    """Plays `games`, a list of states each, and notes how each one started."""

    observation_space = gym.spaces.Discrete(9)
    action_space = gym.spaces.Discrete(5)

    def __init__(self, folder, *games):
        self.games, self.started = list(games), []
        self._bridge = _Bridge(folder)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        path = self._bridge._state_path(options["state"]) if options else None
        self.started.append(path.read_text() if path else "power on")
        self.states = list(self.games.pop(0))
        self.last_state = self.states.pop(0)
        return 0, {"lives": self.last_state["lives"]}

    def step(self, action):
        self.last_state = self.states.pop(0)
        lives = self.last_state["lives"]
        return len(self.states), 99.0, lives == 0, False, {"lives": lives}


@pytest.fixture
def play(tmp_path):
    def build(*games, start_prob=0.0):
        env = PacmanLives(_Games(tmp_path, *games), start_prob)
        env.reset(seed=1)
        return env

    return build


def _steps(env, count):
    seen = [env.step(2) for _ in range(count)]
    return [pytest.approx(reward) for _, reward, *_ in seen], [over for _, _, over, *_ in seen]


def test_a_lost_life_and_the_wait_for_the_next_are_one_step(play):
    waiting = EATEN | {"level_substate": 2, "lives": 2}
    second = EATEN | {"lives": 2}
    env = play([START, EATEN, DEAD, DEAD, waiting, second, second])
    assert _steps(env, 1) == ([1], [False])
    obs, reward, over, _, info = env.step(2)
    assert (obs, reward, over, info["lives"]) == (1, -5, False, 2)
    assert _steps(env, 1) == ([0], [False])


def test_a_clear_is_paid_once_and_the_game_goes_on(play):
    flash = CLEAR | {"level_substate": 12}
    env = play([LAST_DOT, CLEAR, flash, START | {"level": 1}, EATEN | {"level": 1}])
    assert _steps(env, 2) == ([5.05, 1], [False, False])


def test_the_last_life_ends_the_episode_when_it_is_lost(play):
    env = play([START | {"lives": 1}, DEAD | {"lives": 1}, DEAD | {"lives": 0}])
    assert _steps(env, 1) == ([-4], [True])
    assert env.unwrapped.last_state["lives"] == 1


def test_a_level_keeps_no_state_of_the_one_before(play):
    env = play([LAST_DOT] * 30 + [CLEAR] + [START | {"level": 1}] * 10 + [DEAD, EATEN])
    _steps(env, 40)
    assert env.unwrapped.last_state == EATEN and env.own == 0


def test_a_wait_without_end_is_an_error(play, monkeypatch):
    monkeypatch.setattr("killscreen.pacman_lives.WAIT_LIMIT", 3)
    env = play([START] + [DEAD] * 9)
    with pytest.raises(RuntimeError, match="no play after 3 steps"):
        env.step(2)


def test_a_start_near_a_lost_life_ends_with_the_next_one_and_saves_nothing(play):
    third = [LAST_DOT, LAST_DOT] + [EATEN] * 20 + [DEAD]
    env = play([EATEN] * 80 + [DEAD, EATEN], third, start_prob=1.0)
    _steps(env, 80)
    # The one step it takes shows the view where everyone is heading.
    obs, info = env.reset()
    assert (obs, info["practice_start"]) == (21, 1)
    # Steps 65 and 75 are too near step 80 and step 15 too far from it.
    assert env.unwrapped.started[1] in {f"ring{step // 5 % 13}" for step in range(20, 65, 5)}
    assert _steps(env, 21)[1] == [False] * 20 + [True]
    assert env.own == 1


def test_a_start_near_a_lost_life_is_cut_off_when_it_is_survived(play, monkeypatch):
    monkeypatch.setattr(PacmanLives, "LIMIT", 3)
    env = play([EATEN] * 30 + [DEAD, EATEN], [EATEN] * 9, start_prob=1.0)
    assert not any(env.step(2)[3] for _ in range(30))
    env.reset()
    assert [env.step(2)[2:4] for _ in range(3)] == [(False, False)] * 2 + [(False, True)]


def test_a_start_that_is_no_longer_in_play_gives_a_whole_game(play):
    env = play([EATEN] * 30 + [DEAD, EATEN], [LAST_DOT, CLEAR], [START, EATEN], start_prob=1.0)
    _steps(env, 30)
    assert env.reset()[1]["practice_start"] == 0
    assert env.unwrapped.started[2] == "power on"
    assert env.step(2)[1] == 1


def test_a_seed_gives_a_whole_game(play):
    env = play([EATEN] * 30 + [DEAD, EATEN], [START, EATEN], start_prob=1.0)
    _steps(env, 30)
    assert env.reset(seed=2)[1]["practice_start"] == 0
    assert env.unwrapped.started[1] == "power on"


def test_starts_are_drawn_from_the_states_still_kept(play):
    env = play([START])
    env.own = 3 * PacmanLives.KEPT
    assert {env._own_start() for _ in range(1000)} == {f"own{n}" for n in range(PacmanLives.KEPT)}


def test_without_a_lost_life_or_a_share_every_game_is_whole(play):
    env = play([START], [START], start_prob=1.0)
    assert env.reset()[1]["practice_start"] == 0
    env = play([EATEN] * 30 + [DEAD, EATEN], [START])
    _steps(env, 30)
    assert env.own == 1 and env.reset()[1]["practice_start"] == 0
