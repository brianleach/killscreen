import os
from multiprocessing import Value
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from frogger_board import board

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.eval import (
    Mark,
    compare_summaries,
    env_settings,
    evaluate_policy,
    gate_report,
    headline_metrics,
    mark_games,
    parse_seeds,
    play_games,
    random_policy,
    run_episode,
    summarize,
)
from killscreen.pacman_start import PacmanStart


def _summary(**overrides):
    base = {
        "mean_highest_level": 1.0,
        "mean_screens_cleared": 0.0,
        "mean_score": 500.0,
        "mean_dots_eaten": 50.0,
        "mean_ghosts_eaten": 0.0,
        "mean_levels_cleared": 0.0,
        "mean_return": 0.0,
        "mean_steps": 500.0,
        "max_highest_level": 1.0,
    }
    base.update(overrides)
    return base


def _summary_episode():
    keys = ("return", "score", "highest_level", "levels_cleared", "dots_eaten", "ghosts_eaten")
    return dict.fromkeys((*keys, "steps"), 0)


def test_parse_seeds():
    assert parse_seeds("1,3,5") == [1, 3, 5]
    assert parse_seeds("10-12") == [10, 11, 12]
    assert parse_seeds("10000-10002,20000") == [10000, 10001, 10002, 20000]


def test_summarize_reports_level_lives_headline_metrics():
    eps = [
        {
            "seed": 1,
            "return": 0.0,
            "score": 100,
            "highest_level": 2,
            "levels_cleared": 1,
            "dots_eaten": 10,
            "ghosts_eaten": 0,
            "steps": 10,
            "lives_by_level": {1: 3, 2: 3},
            "lives_lost_by_level": {1: 0, 2: 1},
        },
        {
            "seed": 2,
            "return": 0.0,
            "score": 200,
            "highest_level": 3,
            "levels_cleared": 2,
            "dots_eaten": 20,
            "ghosts_eaten": 1,
            "steps": 20,
            "lives_by_level": {1: 3, 2: 2, 3: 1},
            "lives_lost_by_level": {1: 1, 2: 1, 3: 1},
        },
        {
            "seed": 3,
            "return": 0.0,
            "score": 50,
            "highest_level": 1,
            "levels_cleared": 0,
            "dots_eaten": 5,
            "ghosts_eaten": 0,
            "steps": 5,
            "lives_by_level": {1: 3},
            "lives_lost_by_level": {1: 3},
        },
    ]
    assert headline_metrics(eps) == {
        "level1_clears": 2,
        "two_plus_lives": 2,
        "clean_level1": 1,
        "level2_clears": 1,
    }
    summary = summarize(eps)
    assert summary["two_plus_lives"] == 2 and summary["level2_clears"] == 1


@pytest.mark.parametrize(
    ("lost", "level2", "two_plus", "clean"),
    [(0, 3, 1, 1), (0, 4, 1, 1), (1, 2, 1, 0), (1, 3, 1, 0), (2, 1, 0, 0), (2, 2, 0, 0)],
)
def test_an_extra_life_does_not_hide_a_lost_one(lost, level2, two_plus, clean):
    episode = {"highest_level": 2, "lives_by_level": {1: 3, 2: level2}}
    # A summary read back from JSON has text keys.
    for losses in ({1: lost, 2: 3}, {"1": lost, "2": 3}):
        metrics = headline_metrics([episode | {"lives_lost_by_level": losses}])
        assert (metrics["two_plus_lives"], metrics["clean_level1"]) == (two_plus, clean)


class _LevelEnv:
    """One step takes a life while entering level 2, then ends."""

    game = SimpleNamespace(rounds_per_level=1)

    def reset(self, *, seed=None):
        self.t = 0
        return 0, {
            "score": 0,
            "dots_eaten": 0,
            "ghosts_eaten": 0,
            "level_display": 1,
            "lives": 3,
        }

    def step(self, action):
        self.t += 1
        done = self.t >= 2
        return (
            0,
            0.0,
            done,
            False,
            {
                "score": 10,
                "dots_eaten": 0,
                "ghosts_eaten": 0,
                "level_display": 2,
                "lives": 2,
            },
        )


def test_run_episode_records_lives_and_dots_by_level():
    result = run_episode(_LevelEnv(), lambda obs, info: 0, seed=1, max_steps=5)
    assert result["lives_by_level"] == {1: 3, 2: 2}
    assert result["lives_lost_by_level"] == {1: 1, 2: 0}
    assert result["dots_by_level"] == {1: 0, 2: 0}
    assert result["highest_level"] == 2 and result["terminated"] is True


def test_run_episode_counts_no_lives_for_a_game_without_them():
    class Env(_LevelEnv):
        def reset(self, *, seed=None):
            return 0, super().reset()[1] | {"lives": None}

        def step(self, action):
            obs, reward, done, cut, info = super().step(action)
            return obs, reward, done, cut, info | {"lives": None}

    result = run_episode(Env(), lambda obs, info: 0, seed=1, max_steps=5)
    assert result["lives_by_level"] == {1: None, 2: None}
    assert result["lives_lost_by_level"] == {1: 0, 2: 0}


def test_run_episode_counts_every_lost_life_and_no_extra_one():
    levels, lives = [1, 1, 1, 1, 2, 2, 2], [3, 2, 3, 2, 2, 3, 2]

    class Env(_LevelEnv):
        def _info(self):
            info = {"score": 0, "dots_eaten": 0, "ghosts_eaten": 0}
            return info | {"level_display": levels[self.t], "lives": lives[self.t]}

        def reset(self, *, seed=None):
            self.t = 0
            return 0, self._info()

        def step(self, action):
            self.t += 1
            return 0, 0.0, self.t == len(lives) - 1, False, self._info()

    result = run_episode(Env(), lambda obs, info: 0, seed=1)
    assert result["lives_lost_by_level"] == {1: 2, 2: 1}
    assert result["lives_by_level"] == {1: 3, 2: 2}


class _DKEnv:
    """Jump, climb, clear the screen, then die; only the climb counts as height."""

    game = SimpleNamespace(rounds_per_level=1)

    def __init__(self):
        self.state = {
            "step": 0x0C,
            "mario_y": 240,
            "mario_alive": 1,
            "mario_jumping": 0,
            "mario_on_ladder": 0,
            "screen": 1,
            "lives": 3,
        }
        self.last_state = self.state

    def reset(self, *, seed=None):
        self.t = 0
        return 0, {
            "score": 0,
            "dots_eaten": 0,
            "ghosts_eaten": 0,
            "level_display": 1,
            "lives": self.state["lives"],
        }

    def step(self, action):
        self.t += 1
        if self.t == 1:
            self.state = self.state | {"mario_y": 200, "mario_jumping": 1}
        elif self.t == 2:
            self.state = self.state | {
                "mario_y": 220,
                "mario_jumping": 0,
                "mario_on_ladder": 1,
            }
        elif self.t == 3:
            self.state = self.state | {
                "mario_y": 210,
                "mario_on_ladder": 0,
                "screen": 2,
                "lives": 2,
            }
        else:
            self.state = self.state | {"mario_y": 0, "mario_alive": 0, "screen": 1, "lives": 1}
        self.last_state = self.state
        return (
            0,
            0.0,
            self.t >= 4,
            False,
            {
                "score": 0,
                "dots_eaten": 0,
                "ghosts_eaten": 0,
                "level_display": 1,
                "lives": self.state["lives"],
            },
        )


def test_run_episode_records_dk_height_ladders_and_screens():
    result = run_episode(_DKEnv(), lambda obs, info: 0, seed=1, max_steps=5)
    assert result["max_height"] == 30
    assert result["ladder_steps"] == 1
    assert result["screens_cleared"] == 2
    assert result["first_screen_lives"] == 2
    assert result["screens_played"] == ["1-1", "1-2"]
    summary = summarize([result])
    assert summary["mean_max_height"] == 30.0
    assert summary["episodes_with_ladder"] == 1
    assert summary["mean_screens_cleared"] == 2.0


def test_a_screen_counts_as_played_only_once_mario_can_be_moved():
    env = _DKEnv()
    step = env.step

    def end_on_a_screen_not_yet_in_play(action):
        out = step(action)
        if env.t == 4:
            env.state = env.last_state = env.state | {"screen": 3}
        return out

    env.step = end_on_a_screen_not_yet_in_play
    result = run_episode(env, lambda obs, info: 0, seed=1, max_steps=5)
    assert result["screens_played"] == ["1-1", "1-2"]


def test_a_screen_that_comes_again_in_its_level_is_played_again():
    env = _DKEnv()
    step = env.step

    def back_on_the_first_screen(action):
        out = step(action)
        if env.t == 4:
            env.state = env.last_state = env.state | {"mario_alive": 1}
        return out

    env.step = back_on_the_first_screen
    result = run_episode(env, lambda obs, info: 0, seed=1, max_steps=5)
    assert result["screens_played"] == ["1-1", "1-2", "1-1"]


class _FroggerEnv:
    """A step per entry, each with the states seen on the way: `dying` and the level."""

    game = SimpleNamespace(rounds_per_level=1)

    def __init__(self, *steps):
        self.steps = [[board(dying=d, level=n) for d, n in step] for step in steps]

    def _seen(self):
        self.step_states = self.steps[self.t]
        self.last_state = self.step_states[-1]
        info = {"score": 0, "dots_eaten": 0, "ghosts_eaten": 0, "lives": 3}
        return info | {"level_display": self.last_state["level"]}

    def reset(self, *, seed=None):
        self.t = 0
        return 0, self._seen()

    def step(self, action):
        self.t += 1
        return 0, 0.0, self.t == len(self.steps) - 1, False, self._seen()


def test_run_episode_counts_each_lost_frog_once_with_its_cause():
    alive, dying, later = (0, 1), (1, 1), (0, 2)
    env = _FroggerEnv([alive], [alive, dying, dying, alive], [alive, dying], [dying, later])
    result = run_episode(env, lambda obs, info: 0, seed=1)
    # A frog dying on the road, twice; the second is still dying when its step ends.
    assert result["frogs_lost"] == [[1, "traffic", 1], [1, "traffic", 2]]
    summary = summarize([result, result | {"highest_level": 3, "frogs_lost": []}])
    assert summary["frogs_lost"] == {"traffic": 2}
    assert summary["level_clears"] == {1: 2, 2: 1}


def test_run_episode_stops_once_the_level_is_cleared():
    env = _FroggerEnv([(0, 1)], [(0, 2)], [(0, 3)], [(0, 3)], [(0, 4)])
    result = run_episode(env, lambda obs, info: 0, seed=1, stop_after_level=2)
    assert (result["steps"], result["highest_level"], result["terminated"]) == (2, 3, False)


class _QbertEnv:
    """A step per entry, each with the (round from 0, lives, enemy kind) seen on the way."""

    game = resolve_game("qbert")

    def __init__(self, *steps):
        self.steps = [[self._state(*seen) for seen in step] for step in steps]

    def _state(self, level, lives, kind):
        state = dict.fromkeys(self.game.state_keys(), 0)
        state |= {"qbert_row": 5, "qbert_col": 3, "level": level, "lives": lives}
        return state | {"enemy_0_active": 1, "enemy_0_kind": kind}

    def _seen(self):
        self.step_states = self.steps[self.t]
        self.last_state = self.step_states[-1]
        info = {"score": 0, "dots_eaten": 0, "ghosts_eaten": 0, "lives": self.last_state["lives"]}
        return info | {"level_display": self.last_state["level"] + 1}

    def reset(self, *, seed=None):
        self.t = 0
        return 0, self._seen()

    def step(self, action):
        self.t += 1
        info = self._seen()
        return 0, 0.0, self.t == len(self.steps) - 1, False, info


def test_qbert_levels_are_four_rounds_and_lost_lives_have_a_cause():
    coily, ball = 49, 17
    start = [(0, 3, coily)]
    on = [[(n, 2, 0)] for n in range(1, 9)]
    # The state before the lost life says what took it, also when that is the last step's.
    first = [(0, 3, ball), (0, 3, coily), (0, 2, ball)]
    second = [[(1, 2, ball)], [(1, 1, coily)]]
    games = [
        _QbertEnv(start, first, *on),
        _QbertEnv(start, first, *second, *([(n, 1, 0)] for n in range(2, 5))),
        _QbertEnv(start, first, [(1, 2, 0)], [(2, 2, 0)]),
    ]
    results = [run_episode(env, lambda obs, info: 0, seed=1) for env in games]
    assert results[1]["lives_lost"] == [[1, "coily", 1], [2, "red ball", 3]]
    summary = summarize(results)
    assert (summary["level1_clears"], summary["two_plus_lives"]) == (2, 1)
    assert (summary["clean_level1"], summary["level2_clears"]) == (0, 1)
    assert summary["level_clears"] == {1: 2, 2: 1}
    assert summary["round_clears"] == {1: 3, 2: 3, 3: 2, 4: 2, 5: 1, 6: 1, 7: 1, 8: 1}
    assert summary["lives_lost"] == {"coily": 3, "red ball": 1}


def test_a_qbert_game_stops_after_the_level_not_the_round():
    env = _QbertEnv(*([(n, 3, 0)] for n in range(7)))
    result = run_episode(env, lambda obs, info: 0, seed=1, stop_after_level=1)
    assert (result["highest_level"], result["steps"]) == (5, 4)


def test_summarize_counts_first_screen_clears_by_the_lives_left():
    episode = dict.fromkeys(("return", "score", "highest_level", "levels_cleared"), 0)
    episode |= dict.fromkeys(("dots_eaten", "ghosts_eaten", "steps"), 0)
    lives = [None, 1, 2, 3]
    summary = summarize(
        [episode | {"first_screen_lives": n, "lives_by_level": {1: 3}} for n in lives]
    )
    assert summary["first_screen_clears"] == 3
    assert summary["first_screen_two_plus_lives"] == 2
    assert summary["first_screen_clean"] == 1


def test_summarize_counts_the_games_that_reached_and_cleared_each_screen():
    episode = dict.fromkeys(("return", "score", "highest_level", "levels_cleared"), 0)
    episode |= dict.fromkeys(("dots_eaten", "ghosts_eaten", "steps"), 0)
    played = [["1-1", "1-4", "2-1", "2-3"], ["1-1", "1-4"], ["1-1"], ["4-1", "4-2", "4-1"]]
    summary = summarize([episode | {"screens_played": screens} for screens in played])
    assert summary["reached_by_screen"] == {
        "1-1": 3,
        "1-4": 2,
        "2-1": 1,
        "2-3": 1,
        "4-1": 1,
        "4-2": 1,
    }
    assert summary["cleared_by_screen"] == {
        "1-1": 2,
        "1-4": 1,
        "2-1": 1,
        "2-3": 0,
        "4-1": 1,
        "4-2": 1,
    }


def test_summarize_aggregates():
    eps = [
        {
            "seed": 1,
            "return": 1.0,
            "score": 100,
            "highest_level": 1,
            "levels_cleared": 0,
            "dots_eaten": 10,
            "ghosts_eaten": 0,
            "steps": 100,
        },
        {
            "seed": 2,
            "return": 3.0,
            "score": 300,
            "highest_level": 2,
            "levels_cleared": 1,
            "dots_eaten": 30,
            "ghosts_eaten": 2,
            "steps": 300,
        },
    ]
    s = summarize(eps)
    assert s["mean_score"] == 200.0
    assert s["max_highest_level"] == 2.0
    assert s["mean_ghosts_eaten"] == 1.0
    assert s["episodes"] == eps


@pytest.mark.parametrize(("video_seed", "recorded"), [(None, 3), (4, 4)])
def test_evaluate_policy_records_one_episode(monkeypatch, video_seed, recorded):
    videos = {}

    class FakeEnv:
        def __init__(self, *args, **kwargs):
            pass

        def close(self):
            pass

    def fake_run_episode(env, policy, seed, *, max_steps, stop_after_level, video_path):
        videos[seed] = video_path
        return dict.fromkeys(
            (
                "return",
                "score",
                "highest_level",
                "levels_cleared",
                "dots_eaten",
                "ghosts_eaten",
                "steps",
            ),
            0,
        )

    monkeypatch.setattr("killscreen.eval.KillscreenEnv", FakeEnv)
    monkeypatch.setattr("killscreen.eval.run_episode", fake_run_episode)
    evaluate_policy(
        "pacman", lambda seed: None, [3, 4, 5], video_path="out.mp4", video_seed=video_seed
    )
    assert [seed for seed, path in videos.items() if path] == [recorded]


def _play_with_a_mark(monkeypatch, clears, needed, **options):
    """Play games of which `clears` says which clear level 1. Returns the envs made and the
    seeds played."""
    made = []

    class FakeEnv:
        def __init__(self, *args, **kwargs):
            made.append(self)
            self.closed = False

        def close(self):
            self.closed = True

    def fake_run_episode(env, policy, seed, **kwargs):
        lives = {1: 3, 2: 3} if clears[seed] else {1: 3}
        lost = dict.fromkeys(lives, 0)
        return {"seed": seed, "lives_by_level": lives, "lives_lost_by_level": lost}

    monkeypatch.setattr("killscreen.eval.KillscreenEnv", FakeEnv)
    monkeypatch.setattr("killscreen.eval.run_episode", fake_run_episode)
    mark = Mark("level1_clears", needed, len(clears), Value("i", 0))
    seeds = range(len(clears))
    games = play_games("pacman", lambda seed: None, seeds, mark=mark, **options)
    assert all(env.closed for env in made)
    return len(made), [game["seed"] for game in games]


def test_no_game_starts_once_the_mark_is_out_of_reach(monkeypatch, tmp_path):
    clears = [1, 0, 1, 0, 1, 1]
    assert _play_with_a_mark(monkeypatch, clears, 5) == (1, [0, 1, 2, 3])
    # Each recorded game has its own MAME process.
    assert _play_with_a_mark(monkeypatch, clears, 5, record_dir=tmp_path) == (4, [0, 1, 2, 3])


def test_a_recorded_game_is_played_once_its_machine_has_started(monkeypatch, tmp_path):
    mark = Mark("level1_clears", 2, 2, Value("i", 0))
    made = []

    class SlowEnv:
        def __init__(self, *args, **kwargs):
            # Another worker's game misses while this MAME starts.
            mark.add({})
            made.append(self)

        def close(self):
            pass

    monkeypatch.setattr("killscreen.eval.KillscreenEnv", SlowEnv)
    monkeypatch.setattr(
        "killscreen.eval.run_episode", lambda env, policy, seed, **kw: {"seed": seed}
    )
    games = play_games("pacman", lambda seed: None, [0, 1], mark=mark, record_dir=tmp_path)
    assert (len(made), [game["seed"] for game in games]) == (1, [0])


def test_a_mark_that_is_met_or_still_in_reach_stops_nothing(monkeypatch):
    assert _play_with_a_mark(monkeypatch, [1, 1, 1, 0, 0, 1], 1)[1] == [0, 1, 2, 3, 4, 5]
    assert _play_with_a_mark(monkeypatch, [0, 1, 0, 1, 1, 1], 4)[1] == [0, 1, 2, 3, 4, 5]


def test_a_mark_needs_a_known_count_and_a_number_of_games_that_can_be_reached():
    assert mark_games("level2_clears", "20", 20) == 20
    with pytest.raises(ValueError, match="use one of level1_clears, "):
        mark_games("level_clears", "2", 20)
    for games in ("0", "21"):
        with pytest.raises(ValueError, match="cannot be asked of 20"):
            mark_games("level1_clears", games, 20)


def test_a_checkpoint_is_played_with_the_steps_it_was_trained_on(monkeypatch):
    made = {}

    class FakeEnv:
        def __init__(self, game, **kwargs):
            made.update(kwargs)

        def close(self):
            pass

    monkeypatch.setattr("killscreen.eval.KillscreenEnv", FakeEnv)
    monkeypatch.setattr("killscreen.eval.run_episode", lambda *args, **kw: _summary_episode())
    meta = {"obs_mode": "frogger", "frame_skip": 5, "until_ready": True, "stack_frames": 4}
    meta |= {"obs_size": [84, 84], "downscale": "area", "n_actions": 5, "obs_shape": [183]}
    evaluate_policy("frogger", lambda seed: None, [3], **env_settings(meta))
    assert (made["obs_mode"], made["frame_skip"], made["until_ready"]) == ("frogger", 5, True)
    assert made["obs_size"] == (84, 84)


def test_gate_rule_metric_priority():
    base = _summary()
    # No champion promotes.
    assert compare_summaries(base, None)[0] is True
    # Higher level wins even with lower score.
    better_level = _summary(mean_highest_level=1.2, mean_score=10.0)
    assert compare_summaries(better_level, base)[0] is True
    # Lower level loses even with higher score.
    worse_level = _summary(mean_highest_level=0.9, mean_score=9999.0)
    assert compare_summaries(worse_level, base)[0] is False
    # Equal level: score breaks the tie.
    better_score = _summary(mean_score=501.0)
    assert compare_summaries(better_score, base)[0] is True
    # Equal level and score: dots break the tie.
    better_dots = _summary(mean_dots_eaten=51.0)
    assert compare_summaries(better_dots, base)[0] is True
    # Exact tie keeps the champion.
    assert compare_summaries(dict(base), base)[0] is False
    # A cleared screen counts for more than any score, and a level for more than screens.
    promote, reason = compare_summaries(
        _summary(mean_screens_cleared=0.5, mean_score=0.0), _summary()
    )
    assert promote and "screens_cleared" in reason
    assert not compare_summaries(
        _summary(mean_screens_cleared=0.5), _summary(mean_highest_level=2.0)
    )[0]


def test_gate_report_contains_verdict_and_table():
    report = gate_report(
        "cand.pt",
        _summary(mean_score=600.0),
        "champ.pt",
        _summary(),
        True,
        "candidate better on mean_score",
        [1, 2],
    )
    assert "PROMOTE candidate" in report
    assert "| mean_score | 500.00 | 600.00 | +100.00 |" in report
    assert "2 held-out episodes" in report


def test_env_settings_carries_a_start_level_only_when_set():
    meta = {
        "obs_mode": "maze_turns",
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "downscale": "area",
        "obs_size": [84, 84],
    }
    assert "start_level" not in env_settings(meta)
    assert env_settings(meta | {"start_level": 21})["start_level"] == 21


def test_level_clears_do_not_count_levels_before_the_start():
    episodes = [
        _summary_episode()
        | {"highest_level": 23, "levels_cleared": 2, "lives_by_level": {21: 3, 22: 3, 23: 3}},
        _summary_episode()
        | {"highest_level": 22, "levels_cleared": 1, "lives_by_level": {21: 3, 22: 2}},
    ]
    clears = summarize(episodes)["level_clears"]
    assert clears[20] == 0 and clears[21] == 2 and clears[22] == 1


def test_summarize_counts_the_kill_screen_and_lives_lost():
    episodes = [
        _summary_episode()
        | {"highest_level": 256, "reached_killscreen": True, "lives_lost_total": 2},
        _summary_episode()
        | {"highest_level": 40, "reached_killscreen": False, "lives_lost_total": 3},
    ]
    summary = summarize(episodes)
    assert summary["killscreen_reached"] == 1
    assert summary["mean_lives_lost"] == 2.5


def test_start_level_is_pacman_only_and_cannot_be_recorded(tmp_path):
    with pytest.raises(ValueError, match="Pac-Man only"):
        play_games("dkong", lambda seed: None, [0], start_level=21)
    with pytest.raises(ValueError, match="cannot be recorded"):
        play_games("pacman", lambda seed: None, [0], start_level=21, record_dir=tmp_path)


def test_a_start_level_wraps_the_env_and_moves_the_delay_to_the_jump(monkeypatch):
    made, seen = {}, []

    class FakeEnv(gym.Env):
        def __init__(self, game, **kwargs):
            made.update(kwargs)
            self.action_space = gym.spaces.Discrete(1)
            self.observation_space = gym.spaces.Discrete(1)

        def close(self):
            pass

    monkeypatch.setattr("killscreen.eval.KillscreenEnv", FakeEnv)
    monkeypatch.setattr(
        "killscreen.eval.run_episode",
        lambda env, policy, seed, **kw: seen.append(env) or _summary_episode(),
    )
    play_games("pacman", lambda seed: None, [0], start_level=21)
    assert made["start_delay_max_frames"] == 0
    assert isinstance(seen[0], PacmanStart)
    assert seen[0].level == 21
    seen.clear()
    play_games("pacman", lambda seed: None, [0], start_level=21, start_delay_max_frames=30)
    assert seen[0].delay_max_frames == 30


@pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)
def test_run_episode_with_random_policy():
    env = KillscreenEnv("pacman", start_delay_max_frames=0, sticky_action_prob=0.0)
    try:
        policy = random_policy(len(env.game.actions), seed=0)
        result = run_episode(env, policy, seed=5, max_steps=30)
    finally:
        env.close()
    assert result["steps"] == 30
    assert result["highest_level"] >= 1
    assert result["dots_eaten"] >= 0


@pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)
def test_evaluate_policy_is_deterministic():
    kwargs = dict(max_steps=20, start_delay_max_frames=0, sticky_action_prob=0.0)
    a = evaluate_policy("pacman", lambda seed: random_policy(5, seed=seed), [3, 4], **kwargs)
    b = evaluate_policy("pacman", lambda seed: random_policy(5, seed=seed), [3, 4], **kwargs)
    assert np.allclose(a["mean_score"], b["mean_score"])
    assert [e["score"] for e in a["episodes"]] == [e["score"] for e in b["episodes"]]


@pytest.mark.parametrize("start", [2, 3, 21])
def test_a_game_that_starts_past_level_one_counts_for_no_level_one_or_two_clear(start):
    episode = _summary_episode() | {
        "highest_level": start + 1,
        "lives_by_level": {start: 3, start + 1: 3},
        "lives_lost_by_level": {start: 0, start + 1: 0},
    }
    assert set(headline_metrics([episode]).values()) == {0}


def test_an_old_result_without_lives_by_level_still_counts_its_level_two_clear():
    episode = _summary_episode() | {"highest_level": 3}
    assert headline_metrics([episode])["level2_clears"] == 1


def test_the_last_screen_counts_as_cleared_when_the_level_went_up():
    played = {"screens_played": ["1-1", "1-4"]}
    stopped = _summary_episode() | played | {"highest_level": 2}
    lost = _summary_episode() | played | {"highest_level": 1}
    assert summarize([stopped, lost])["cleared_by_screen"] == {"1-1": 2, "1-4": 1}
