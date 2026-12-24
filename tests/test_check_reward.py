import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from test_maze import _at, _vram  # noqa: E402

from killscreen.dkong_route import PLAYING, BarrelScreen  # noqa: E402
from killscreen.env import resolve_game  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_reward  # noqa: E402


def _args(*words):
    parser = check_reward.training_parser()
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10)
    return parser.parse_args(words)


class _Env:
    """Pays 1 a step and loses a life on the second of four."""

    def __init__(self):
        self.unwrapped, self.seeds, self.closed = self, [], False

    def reset(self, *, seed):
        self.seeds.append(seed)
        self.steps = 0
        return None, {"lives": 2}

    def step(self, action):
        self.steps += 1
        return None, 1.0, self.steps == 4, False, {"lives": 2 - (self.steps >= 2)}

    def close(self):
        self.closed = True


@pytest.fixture
def played(monkeypatch):
    """Replaces the env, and returns it with what it was made from."""
    env, given = _Env(), {}

    def make_env(**kwargs):
        given.update(kwargs)
        return env

    monkeypatch.setattr(check_reward, "make_env", make_env)
    return env, given


def _still(env):
    return lambda: 0


def test_a_player_plays_the_training_env_and_its_returns_are_added_up(played):
    env, given = played
    args = _args("--game", "dkong", "--obs-mode", "dkong", "--barrel-screen", "--gamma", "0.5")
    args.games = 2
    means = check_reward.play(args, _still)
    assert means == {"return": 4, "discounted": 1.875, "steps": 4, "cut": 0}
    assert given["wrapper"] is BarrelScreen
    assert given == check_reward.training_env(args) | {"game": "dkong", "include_vram": False}
    assert env.seeds == [args.seed, None]
    assert env.closed


def test_a_return_that_ends_with_a_life_is_not_counted_past_it(played):
    means = check_reward.play(_args("--gamma", "0.5", "--life-loss-ends-return"), _still)
    assert (means["return"], means["discounted"]) == (4, 1.5)


def test_a_long_episode_is_cut_and_counted_as_cut(played):
    args = _args()
    args.max_steps = 3
    means = check_reward.play(args, _still)
    assert (means["steps"], means["cut"]) == (3, 1)


@pytest.mark.parametrize(
    ("returns", "verdict"),
    [
        ((-1.0, 0.5, 0.6), None),
        ((0.6, 0.5, 0.6), "stands still earns as much"),
        ((-1.0, 0.7, 0.6), "acts at random earns as much"),
    ],
)
def test_a_reward_that_does_not_pay_the_way_most_is_an_error(monkeypatch, capsys, returns, verdict):
    left = iter(returns)
    monkeypatch.setattr(
        check_reward,
        "play",
        lambda *_: {"return": 0.0, "discounted": next(left), "steps": 1.0, "cut": 0},
    )
    monkeypatch.setattr("sys.argv", ["check_reward.py"])
    if verdict:
        with pytest.raises(SystemExit, match=verdict):
            check_reward.main()
    else:
        check_reward.main()
        assert "heading for the goal earns the most" in capsys.readouterr().out


def test_without_a_plain_way_nothing_is_judged(monkeypatch, capsys, played):
    monkeypatch.setattr(check_reward, "way_to_goal", lambda env: None)
    monkeypatch.setattr("sys.argv", ["check_reward.py", "--games", "1"])
    check_reward.main()
    out = capsys.readouterr().out
    assert "acts at random" in out
    assert "no plain way to the goal exists" in out


def test_near_death_starts_are_not_judged(monkeypatch, capsys):
    monkeypatch.setattr(
        check_reward, "play", lambda *_: {"return": 0.0, "discounted": 0.0, "steps": 1.0, "cut": 0}
    )
    monkeypatch.setattr("sys.argv", ["check_reward.py", "--near-deaths", "0.5"])
    check_reward.main()
    out = capsys.readouterr().out
    assert "heads for the goal" not in out
    assert "nothing was checked" in out


def _game_env(name, **kwargs):
    env = {"game": resolve_game(name), "frame_skip": 4, "until_ready": False, "_last_action": 0}
    return SimpleNamespace(**(env | kwargs))


def test_the_planners_play_only_with_the_steps_they_were_made_for():
    for game, frame_skip in (("frogger", 5), ("qbert", 4)):
        env = _game_env(game, frame_skip=frame_skip, until_ready=True)
        assert check_reward.way_to_goal(env)
        env.until_ready = False
        assert check_reward.way_to_goal(env) is None
    assert check_reward.way_to_goal(_game_env("btime")) is None


def test_pacman_goes_to_the_nearest_dot_and_keeps_going_on_it():
    env = _game_env("pacman")
    choose = check_reward.way_to_goal(env)
    names = env.game.action_names()
    env.last_state = _at(1, 0)
    env.last_vram = _vram([".  .", "####"])
    assert names[choose()] == "right"
    env.last_state = _at(0, 0)
    assert names[choose()] == "right"
    env.last_vram = _vram(["   .", "####"])
    assert names[choose()] == "left"


def test_mario_climbs_the_barrel_screen_and_waits_while_he_is_not_in_play():
    env = _game_env("dkong")
    state = dict.fromkeys(env.game.state_keys(), 0)
    state |= {"screen": 1, "step": PLAYING, "mario_alive": 1, "mario_x": 60, "mario_y": 240}
    env.last_state = state
    choose = check_reward.way_to_goal(env)
    names = env.game.action_names()
    assert names[choose()] == "right"
    state["mario_x"] = 203
    state["mario_y"] = 235
    assert names[choose()] == "up"
    state["mario_alive"] = 0
    assert names[choose()] == "noop"
