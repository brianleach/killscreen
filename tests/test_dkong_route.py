import gymnasium as gym
import pytest

from killscreen import vec
from killscreen.dkong_route import PLAYING, BarrelScreen, screen_reward

BOTTOM = {"mario_x": 100, "mario_y": 240, "mario_on_ladder": 0}
START = BOTTOM | {"mario_alive": 1, "step": PLAYING, "lives": 3, "screen": 1}


@pytest.mark.parametrize(
    ("before", "after", "reward"),
    [
        ({}, {"mario_x": 112}, 12 / 60),
        ({"mario_x": 112}, {}, -12 / 60),
        ({}, {"mario_x": 112, "mario_alive": 0}, 0),
        ({}, {"mario_x": 112, "step": 0x0D}, 0),
        ({"mario_x": 112, "mario_alive": 0}, {}, 0),
        ({"mario_alive": 0}, {"mario_x": 112, "lives": 2}, -5),
        ({}, {"mario_x": 112, "screen": 4}, 10),
        ({}, {"lives": 2, "screen": 4}, 10),
    ],
)
def test_a_step_is_paid_for_progress_a_lost_life_or_a_clear(before, after, reward):
    assert screen_reward(START | before, START | after) == pytest.approx(reward)


class _Env(gym.Env):
    observation_space = gym.spaces.Discrete(9)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, *states, terminated=False):
        self.states, self.terminated = list(states), terminated
        self.last_state = self.states.pop(0)

    def step(self, action):
        self.last_state = self.states.pop(0)
        return 7, 99.0, self.terminated, False, {"lives": 3}


def test_the_wrapper_replaces_the_reward_and_ends_when_the_screen_is_left():
    env = BarrelScreen(_Env(START, START | {"mario_x": 112}, START | {"screen": 4}))
    assert env.step(0) == (7, pytest.approx(12 / 60), False, False, {"lives": 3})
    assert env.step(0) == (7, 10.0, True, False, {"lives": 3})


def test_the_wrapper_still_ends_when_the_game_does():
    env = BarrelScreen(_Env(START, START | {"lives": 0}, terminated=True))
    assert env.step(0)[1:3] == (-5.0, True)


def test_a_vector_env_wraps_each_env(monkeypatch):
    made = []
    monkeypatch.setattr(
        vec, "KillscreenEnv", lambda game, **kw: made.append((game, kw)) or _Env({})
    )
    monkeypatch.setattr(vec.gym.vector, "AsyncVectorEnv", lambda fns: [fn() for fn in fns])
    envs = vec.make_vector_env("dkong", 2, wrapper=BarrelScreen, obs_mode="dkong")
    assert [type(env) for env in envs] == [BarrelScreen] * 2
    assert made == [("dkong", {"obs_mode": "dkong"})] * 2
    assert [type(env) for env in vec.make_vector_env("dkong", 1)] == [_Env]
