"""Synthetic tests for the multi-screen Donkey Kong playthrough driver."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("killscreen_dkong_sim")

from killscreen.dkong_rom import motion_tables  # noqa: E402
from killscreen.dkong_sim_play import (  # noqa: E402
    BarrelController,
    BarrelMap,
    Playthrough,
    SceneProvider,
    bonus_start_hundreds,
)


def synthetic_barrel_scene(level: int = 1) -> dict:
    return {
        "name": "synthetic-barrels",
        "screen": "barrels",
        "level": level,
        "screen_position": 0,
        "initial_lives": 3,
        "bonus_start_hundreds": bonus_start_hundreds(level),
        "world_left": 16,
        "world_right": 239,
        "world_top": 0,
        "world_bottom": 240,
        "spawn": {"x": 40, "y": 240},
        "platforms": [
            {"x0": 16, "y0": 240, "x1": 239, "y1": 240},
            {"x0": 80, "y0": 48, "x1": 160, "y1": 48},
        ],
        "ladders": [{"x": 100, "bottom_y": 240, "top_y": 48, "broken": False}],
        "items": [],
        "difficulty": min(max(level, 1), 5),
        "fall_death_px": 15,
        "extra_life_score": 7000,
        "rng": {"random": 0, "frame_clock": 0, "idle_loops": 0},
        "tables": motion_tables(),
        "barrel": {
            "girders": [
                {"segments": [{"x0": 16, "y0": 240, "x1": 239, "y1": 240}]},
            ],
            "goal_y": 48,
        },
    }


def test_bonus_start_wraps_at_level_22() -> None:
    assert bonus_start_hundreds(1) == 50
    assert bonus_start_hundreds(4) == 80
    assert bonus_start_hundreds(21) == 80
    assert bonus_start_hundreds(22) == 4


def test_scene_provider_adjusts_level_and_position(tmp_path: Path) -> None:
    path = tmp_path / "barrel.json"
    path.write_text(json.dumps(synthetic_barrel_scene()))
    provider = SceneProvider(path)
    kill = provider.scene_for("barrels", 22, 0)
    assert kill["bonus_start_hundreds"] == 4
    assert kill["difficulty"] == 5
    rivets = provider.scene_for("rivets", 3, 2)
    assert rivets["screen"] == "rivets"
    assert rivets["level"] == 3
    assert rivets["screen_position"] == 2
    assert rivets["bonus_start_hundreds"] == 70
    assert rivets["difficulty"] == 3
    conveyors = provider.scene_for("conveyors", 4, 1)
    assert conveyors["screen_position"] == 1
    assert conveyors["bonus_start_hundreds"] == 80
    elevators = provider.scene_for("elevators", 2, 1)
    assert elevators["screen_position"] == 1
    assert elevators["bonus_start_hundreds"] == 60


def test_barrel_map_routes_to_ladder_and_up(tmp_path: Path) -> None:
    scene = synthetic_barrel_scene()
    barrel_map = BarrelMap(scene)
    state = {
        "mario": {
            "x": 40 << 8,
            "y": 240 << 8,
            "alive": True,
            "on_ladder": False,
            "jumping": False,
            "landing": 0,
        },
        "barrels": [],
    }
    assert barrel_map.route_move(state) == "right"
    state["mario"]["x"] = 100 << 8
    assert barrel_map.route_move(state) == "up"
    state["mario"]["on_ladder"] = True
    state["mario"]["y"] = 200 << 8
    assert barrel_map.route_move(state) == "up"
    assert barrel_map.frames_left(state) < barrel_map.frames_left(
        {**state, "mario": {**state["mario"], "y": 240 << 8}}
    )

    controller = BarrelController(scene)
    from killscreen_dkong_sim import PySim

    sim = PySim(json.dumps(scene))
    live = sim.state()
    assert controller.base_move(live, None, "noop", 26) == "right"
    assert controller.progress(live) > 0


def test_kill_screen_bonus_timeout_death_and_respawn(tmp_path: Path) -> None:
    from killscreen_dkong_sim import PySim

    path = tmp_path / "barrel.json"
    path.write_text(json.dumps(synthetic_barrel_scene(22)))
    driver = Playthrough(path, start=("barrels", 22, 0))
    raw = json.loads(driver.sim.state_json())
    raw["bonus_start"] = 4
    raw["bonus_left"] = 1
    raw["throw_wanted"] = True
    raw["bonus_timeout_active"] = 0
    raw["bonus_timeout_timer"] = 0
    driver.sim = PySim.from_json(json.dumps(driver.scene), json.dumps(raw))
    state = driver.state()
    assert state["level"] == 22
    assert state["bonus_start"] == 4
    timeout_deaths = 0
    for _ in range(500):
        state = driver.step_action("noop").state
        if state["phase"] == "dying" and state.get("timeout_death"):
            timeout_deaths += 1
            break
        if state["done"]:
            break
    assert timeout_deaths == 1
    assert state["level"] == 22
    lives = state["lives"]
    for _ in range(600):
        state = driver.step_action("noop").state
        if state["phase"] == "playing":
            break
    assert state["phase"] == "playing"
    assert state["lives"] == lives - 1
    assert state["level"] == 22


def test_playthrough_starts_on_requested_screen(tmp_path: Path) -> None:
    path = tmp_path / "barrel.json"
    path.write_text(json.dumps(synthetic_barrel_scene()))
    driver = Playthrough(path, start=("rivets", 1, 1))
    state = driver.state()
    assert state["screen"] == "rivets"
    assert state["screen_position"] == 1
    assert driver.scene["screen"] == "rivets"
