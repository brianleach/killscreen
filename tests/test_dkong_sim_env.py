"""Synthetic tests for the simulator-backed Donkey Kong environment.

Uses a tiny made-up scene, never real screen geometry or ROM data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("killscreen_dkong_sim")

from killscreen.dkong_sim_env import STATE_OBS_DIM, SimDkongEnv  # noqa: E402

HERE = Path(__file__).resolve().parent
SYNTHETIC_SCENE = HERE.parent / "sim" / "dkong" / "validation" / "synthetic_scene.json"


def _scene() -> dict:
    return json.loads(SYNTHETIC_SCENE.read_text())


def _env(**kwargs) -> SimDkongEnv:
    defaults = {
        "sticky_action_prob": 0.0,
        "start_delay_max_frames": 0,
        "frame_skip": 1,
    }
    defaults.update(kwargs)
    return SimDkongEnv(SYNTHETIC_SCENE, **defaults)


def test_env_reset_and_step_contract() -> None:
    env = _env()
    obs, info = env.reset(seed=1)
    assert env.observation_space.shape == (STATE_OBS_DIM,)
    assert env.action_space.n == 8
    assert obs.shape == (STATE_OBS_DIM,)
    assert obs.dtype == np.float32
    assert info["score"] == 0
    assert info["level"] == 1
    assert info["lives"] == 3
    assert info["screen"] == 0
    assert info["mario_x"] == 40
    assert info["mario_y"] == 100
    assert info["frame"] == 0
    assert env.last_state["mario_alive"] == 1

    obs, reward, terminated, truncated, info = env.step(2)
    assert not terminated and not truncated
    assert reward == 0.0
    assert info["frame"] == 1
    assert env.last_state["mario_x"] == 40
    for _ in range(3):
        env.step(2)
    assert env.last_state["mario_x"] == 42
    assert obs.shape == (STATE_OBS_DIM,)
    env.close()


def test_sticky_actions_and_start_delay() -> None:
    env = _env(sticky_action_prob=0.0, frame_skip=1)
    env.reset(seed=2)
    env.step(2)
    env.sticky_action_prob = 1.0
    for _ in range(5):
        env.step(3)  # sticky forces the previous action (right)
    assert env.last_state["mario_x"] > 40

    delayed = _env(start_delay_max_frames=12, frame_skip=1)
    delayed.reset(seed=4)
    delay = delayed.last_state["frame"]
    assert 0 <= delay <= 12

    same = _env(start_delay_max_frames=12, frame_skip=1)
    same.reset(seed=4)
    assert same.last_state == delayed.last_state
    delayed.close()
    same.close()
    env.close()


def test_save_load_and_reset_from_state() -> None:
    env = _env()
    env.reset(seed=3)
    env.step(2)
    env.step(2)
    env.step(2)
    env.step(0)
    saved = env.last_state
    env.save_state("snap")
    for _ in range(3):
        env.step(2)
    assert env.last_state["mario_x"] != saved["mario_x"]

    obs, info = env.load_state("snap")
    assert env.last_state == saved
    assert info["mario_x"] == saved["mario_x"]
    assert obs.shape == (STATE_OBS_DIM,)

    obs, info = env.reset(options={"state": "snap", "frames": 3})
    assert info["frame"] == saved["frame"] + 3
    assert env.last_state["mario_x"] == saved["mario_x"]
    env.close()


def test_collectible_reward_and_termination() -> None:
    scene = _scene()
    scene["items"] = [
        {
            "id": 1,
            "x": 46,
            "y": 95,
            "w": 10,
            "h": 10,
            "kind": "collectible",
            "points": 100,
        }
    ]
    env = SimDkongEnv(
        scene,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        frame_skip=1,
    )
    env.reset(seed=1)
    total = 0.0
    for _ in range(20):
        _, reward, terminated, truncated, info = env.step(2)
        total += reward
        if info["score"]:
            break
    assert info["score"] == 100
    assert total >= 100.0
    assert not terminated and not truncated

    goal_scene = _scene()
    goal_scene["items"] = [
        {
            "id": 2,
            "x": 35,
            "y": 95,
            "w": 10,
            "h": 10,
            "kind": "goal",
            "points": 0,
        }
    ]
    goal_env = SimDkongEnv(
        goal_scene,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        frame_skip=1,
    )
    goal_env.reset(seed=1)
    _, reward, terminated, truncated, info = goal_env.step(0)
    assert terminated and not truncated
    assert info["game_state"] == 2
    assert reward == 0.0
    env.close()
    goal_env.close()


def test_invalid_arguments_and_bad_scene() -> None:
    with pytest.raises(ValueError):
        SimDkongEnv(SYNTHETIC_SCENE, obs_mode="pixels")
    with pytest.raises(ValueError):
        SimDkongEnv(SYNTHETIC_SCENE, sticky_action_prob=1.5)
    with pytest.raises(ValueError):
        SimDkongEnv(SYNTHETIC_SCENE, start_delay_max_frames=-1)
    with pytest.raises(ValueError):
        SimDkongEnv(SYNTHETIC_SCENE, frame_skip=0)
    env = _env()
    env.reset(seed=1)
    with pytest.raises(ValueError):
        env.step(8)
    env.close()
    bad = _scene()
    bad["platforms"] = []
    bad_env = SimDkongEnv(bad)
    with pytest.raises(ValueError):
        bad_env.reset(seed=1)
    bad_env.close()
