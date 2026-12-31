"""Multi-screen playthrough driver for the clean-room Donkey Kong simulator.

This module drives ``killscreen_dkong_sim.PySim`` through Donkey Kong's screen sequence,
swapping in the right runtime scene whenever the game changes screen, level or screen
position. Controllers are plain Python rule/lookahead planners that read the simulator state
directly and clone the simulator to try short plans ahead.

Runtime scene JSON stays under gitignored ``data/`` or a temporary directory; nothing real
is committed here.
"""

from __future__ import annotations

import heapq
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import killscreen_dkong_sim

from killscreen.dkong_rom import with_tables

NOOP, LEFT, RIGHT, UP, DOWN, JUMP, JUMP_LEFT, JUMP_RIGHT = range(8)
ACTION_IDS = {
    "noop": NOOP,
    "left": LEFT,
    "right": RIGHT,
    "up": UP,
    "down": DOWN,
    "jump": JUMP,
    "jump_left": JUMP_LEFT,
    "jump_right": JUMP_RIGHT,
}
ACTION_NAMES = {value: key for key, value in ACTION_IDS.items()}

SCREEN_NAMES = {1: "barrels", 2: "conveyors", 3: "elevators", 4: "rivets"}
SCREEN_IDS = {name: key for key, name in SCREEN_NAMES.items()}


def bonus_start_hundreds(level: int) -> int:
    """Starting bonus in hundreds; the game's byte wraps at level 22 to 4, then caps at 80."""
    value = (level * 10 + 40) & 0xFF
    return 80 if value >= 81 else value


def _validation_dir() -> Path:
    root = Path(__file__).resolve().parents[2]
    path = root / "sim" / "dkong" / "validation"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


class SceneProvider:
    """Builds per-screen runtime scenes for any (screen, level, position)."""

    def __init__(self, barrel_scene_path: str | Path) -> None:
        self.barrel_path = Path(barrel_scene_path)
        if not self.barrel_path.exists():
            raise FileNotFoundError(
                f"barrel scene not found: {self.barrel_path}; extract one from MAME into "
                "gitignored data/ or pass --barrel-scene"
            )
        self.barrel_template = with_tables(json.loads(self.barrel_path.read_text()))
        _validation_dir()
        import replay_conveyor
        import replay_elevator
        import replay_rivet

        self._conveyor = replay_conveyor.conveyor_scene
        self._elevator = replay_elevator.elevator_scene
        self._rivet = replay_rivet.rivet_scene
        self._cache: dict[tuple[str, int, int], dict[str, Any]] = {}

    def scene_for(self, screen: str, level: int, position: int) -> dict[str, Any]:
        key = (screen, level, position)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if screen == "barrels":
            scene = json.loads(json.dumps(self.barrel_template))
            scene["name"] = f"dkong_barrel_level{level}"
            scene["level"] = level
            scene["screen_position"] = position
            scene["bonus_start_hundreds"] = bonus_start_hundreds(level)
            scene["difficulty"] = min(max(level, 1), 5)
        elif screen == "conveyors":
            scene = self._conveyor(level)
            scene["screen_position"] = position
            scene["bonus_start_hundreds"] = bonus_start_hundreds(level)
            scene["difficulty"] = min(max(level, 1), 5)
        elif screen == "elevators":
            scene = self._elevator(level)
            scene["screen_position"] = position
            scene["bonus_start_hundreds"] = bonus_start_hundreds(level)
            scene["difficulty"] = min(max(level, 1), 5)
        elif screen == "rivets":
            scene = self._rivet()
            scene["level"] = level
            scene["screen_position"] = position
            scene["bonus_start_hundreds"] = bonus_start_hundreds(level)
            scene["difficulty"] = min(max(level, 1), 5)
        else:
            raise ValueError(f"unknown screen {screen!r}")
        scene["tables"] = self.barrel_template["tables"]
        self._cache[key] = scene
        return scene


def state_key(state: dict[str, Any]) -> tuple[str, int, int]:
    return (str(state["screen"]), int(state["level"]), int(state["screen_position"]))


def mario_px(state: dict[str, Any]) -> tuple[int, int]:
    mario = state["mario"]
    return int(mario["x"]) >> 8, int(mario["y"]) >> 8


def playing(state: dict[str, Any]) -> bool:
    return state["phase"] == "playing" and bool(state["mario"]["alive"])


def route_state(state: dict[str, Any]) -> dict[str, Any]:
    """Adapt a simulator state to the flat key names used by the route modules."""
    mario = state["mario"]
    phase = str(state["phase"])
    out: dict[str, Any] = {
        "mario_x": int(mario["x"]) >> 8,
        "mario_y": int(mario["y"]) >> 8,
        "mario_alive": int(bool(mario["alive"])),
        "mario_on_ladder": int(bool(mario["on_ladder"])),
        "mario_on_lift": int(bool(mario["on_lift"])),
        "mario_jumping": int(bool(mario["jumping"])),
        "mario_jump_frames": int(mario["jump_frames"]),
        "mario_past_apex": int(bool(mario["past_apex"])),
        "mario_fell": int(bool(mario["fell"])),
        "mario_landing": int(mario["landing"]),
        "mario_hammer": int(bool(mario["hammer"])),
        "mario_vx": int(mario["vx"]),
        "mario_launch": int(mario["launch"]),
        "mario_walk_phase": int(mario["walk_phase"]),
        "step": {"playing": 12, "dying": 13, "screen_clear": 22, "game_over": 0}.get(phase, 0),
        "screen": SCREEN_IDS.get(str(state["screen"]), 0),
        "level": int(state["level"]),
        "screen_position": int(state["screen_position"]),
        "score": int(state["score"]),
        "lives": int(state["lives"]),
        "bonus_start": int(state["bonus_start"]),
        "bonus_left": int(state["bonus_left"]),
        "blue_bonus": int(state["blue_bonus"]),
        "bonus_timer": int(state["bonus_timer"]),
        "difficulty": int(state["difficulty"]),
        "difficulty_counter": int(state["difficulty_counter"]),
        "fire_counter": int(state["fire_counter"]),
        "rivets_left": int(state.get("rivets_left", 0)),
        "belt_way": int(state.get("belt_way", 0)),
        "belt_count": int(state.get("belt_count", 0)),
        "middle_belt_way": int(state.get("middle_belt_way", 0)),
        "middle_belt_count": int(state.get("middle_belt_count", 0)),
        "pie_flag": int(state.get("pie_flag", 0)),
        "pie_timer": int(state.get("pie_timer", 0)),
        "conveyor_fire_count": int(state.get("conveyor_fire_count", 0)),
        "lift_timer": int(state.get("lift_timer", 0)),
        "spring_flag": int(state.get("spring_flag", 0)),
        "timeout_death": int(bool(state.get("timeout_death", False))),
    }
    for index, present in enumerate(state.get("rivet_present", [])):
        out[f"rivet_{index}_present"] = int(bool(present))
    for index, fire in enumerate(state.get("fireballs", [])):
        for part in (
            "status",
            "x",
            "y",
            "way",
            "base",
            "wait",
            "frozen",
            "end",
            "bob",
            "climb",
            "anim",
            "mark",
            "ladder_top",
        ):
            value = fire.get(part, 0)
            out[f"fireball_{index}_{part}"] = (
                int(bool(value)) if part == "ladder_top" else int(value)
            )
    for index, hammer in enumerate(state.get("hammers", [])):
        out[f"hammer_{index}_there"] = int(bool(hammer["there"]))
        out[f"hammer_{index}_used"] = int(bool(hammer["used"]))
        out[f"hammer_{index}_x"] = int(hammer["x"])
        out[f"hammer_{index}_y"] = int(hammer["y"])
    for index, pie in enumerate(state.get("pies", [])):
        out[f"pie_{index}_status"] = int(pie["status"])
        out[f"pie_{index}_x"] = int(pie["x"])
        out[f"pie_{index}_y"] = int(pie["y"])
    for index, ladder in enumerate(state.get("side_ladders", [])):
        for part in ("phase", "count", "y", "anim", "timer"):
            out[f"side_ladder_{index}_{part}"] = int(ladder.get(part, 0))
        out[f"side_ladder_{index}_fresh"] = int(bool(ladder.get("fresh", False)))
    for index, lift in enumerate(state.get("lifts", [])):
        for part in ("status", "x", "y"):
            out[f"lift_{index}_{part}"] = int(lift[part])
    for index, spring in enumerate(state.get("springs", [])):
        for part in ("status", "x", "y", "arc"):
            out[f"spring_{index}_{part}"] = int(spring[part])
    return out


@dataclass
class StepInfo:
    events: list[str]
    state: dict[str, Any]
    scene_changed: tuple[str, int, int] | None


class Playthrough:
    """Drives PySim through screens, switching scenes when the game moves on."""

    def __init__(
        self,
        barrel_scene: str | Path,
        *,
        step_frames: int = 4,
        controllers: dict[str, Any] | None = None,
        start: tuple[str, int, int] = ("barrels", 1, 0),
    ) -> None:
        self.provider = SceneProvider(barrel_scene)
        self.step_frames = int(step_frames)
        key = (str(start[0]), int(start[1]), int(start[2]))
        self.scene = self.provider.scene_for(*key)
        if key[1] >= 22 and int(self.scene["rng"]["idle_loops"]) % 2 == 0:
            # The simulator keeps idle_loops fixed; an even byte closes the barrel throw
            # window at half bonus, so the level-22 kill screen would never make its fourth
            # throw or time out. Keep the parity odd there, as the real game's idle loop
            # count changes from frame to frame.
            self.scene = json.loads(json.dumps(self.scene))
            self.scene["rng"]["idle_loops"] = 1
        self.sim = killscreen_dkong_sim.PySim(json.dumps(self.scene))
        self.key = key
        self.controllers = controllers if controllers is not None else default_controllers()
        if key[0] == "barrels" and "barrels" not in self.controllers:
            self.controllers["barrels"] = BarrelController(self.scene)
        self.last_action = "noop"
        self.frame = 0
        self.transitions: list[tuple[str, int, int, int]] = []
        self.life_losses: list[dict[str, Any]] = []
        self.timeout_deaths: list[dict[str, Any]] = []
        self.max_level = 1
        self.kill_screen_seen = False

    def state(self) -> dict[str, Any]:
        return self.sim.state()

    def _switch_scene(self, state: dict[str, Any]) -> tuple[str, int, int] | None:
        key = state_key(state)
        if key == self.key:
            return None
        self.key = key
        self.scene = self.provider.scene_for(*key)
        self.sim.set_scene_json(json.dumps(self.scene))
        if key[1] >= 22 and int(state["rng"]["idle_loops"]) % 2 == 0:
            idle = int(state["rng"]["idle_loops"]) | 1
            self.sim.set_rng(
                int(state["rng"]["random"]),
                int(state["rng"]["frame_clock"]),
                idle,
            )
            state["rng"]["idle_loops"] = idle
        self.transitions.append((key[0], key[1], key[2], int(state["frame"])))
        if key[1] > self.max_level:
            self.max_level = key[1]
        if key[1] >= 22:
            self.kill_screen_seen = True
        for controller in self.controllers.values():
            if hasattr(controller, "reset"):
                controller.reset()
        if key[0] == "barrels":
            controller = self.controllers.get("barrels")
            if controller is None:
                self.controllers["barrels"] = BarrelController(self.scene)
            else:
                controller.set_scene(self.scene)
        return key

    def step_action(self, action: str, frames: int | None = None) -> StepInfo:
        frames = self.step_frames if frames is None else frames
        result = json.loads(self.sim.step(ACTION_IDS[action], frames))
        self.last_action = action
        self.frame += frames
        state = self.sim.state()
        changed = self._switch_scene(state)
        return StepInfo(list(result.get("events", [])), state, changed)

    def choose_action(self, state: dict[str, Any]) -> str:
        screen = str(state["screen"])
        controller = self.controllers.get(screen)
        if controller is None:
            return "noop"
        return controller.choose(self, state)


class Controller:
    """Shared plan-search helper for screen controllers."""

    REPLAN = 4
    HORIZON = 16
    SETTLE = 4
    QUICK_PROGRESS = 4.0
    STALL_LIMIT = 8
    DEATH = 10000.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.before: dict[str, Any] | None = None
        self.plan: tuple[Any, list[str]] | None = None
        self.due = 0
        self.last_state: dict[str, Any] | None = None
        self.search_calls = 0
        self.stall = 0
        self.best_progress: float | None = None
        self._ctx: Any = None
        self._live_ctx = self.new_eval_context()
        self._adapt_cache: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def adapted(self, state: dict[str, Any]) -> dict[str, Any]:
        for cached_state, cached in self._adapt_cache:
            if cached_state is state:
                return cached
        if len(self._adapt_cache) >= 4:
            self._adapt_cache.clear()
        value = route_state(state)
        self._adapt_cache.append((state, value))
        return value

    def new_eval_context(self) -> Any:
        return None

    def observe(
        self,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        ctx: Any,
    ) -> Any:
        return ctx

    def progress(self, state: dict[str, Any]) -> float:
        raise NotImplementedError

    def base_move(
        self,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        style: Any,
    ) -> str:
        raise NotImplementedError

    def guard(
        self,
        move: str,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
    ) -> str:
        if move.startswith("jump") and last.startswith("jump"):
            return "noop"
        return move

    def danger_penalty(self, state: dict[str, Any]) -> float:
        return 0.0

    def cleared(self, start: dict[str, Any], state: dict[str, Any]) -> bool:
        if state["screen"] != start["screen"] or state["level"] != start["level"]:
            return True
        if state["phase"] == "screen_clear":
            return True
        return False

    def dead(self, start: dict[str, Any], state: dict[str, Any]) -> bool:
        return (
            state["phase"] in ("dying", "game_over")
            or int(state["lives"]) < int(start["lives"])
            or not bool(state["mario"]["alive"])
            or bool(state["mario"]["fell"])
        )

    def default_plan(self, state: dict[str, Any], last: str) -> tuple[Any, list[str]]:
        return ("route", [])

    def plans(self, state: dict[str, Any], last: str) -> list[tuple[Any, list[str]]]:
        style, _ = self.default_plan(state, last)
        plans: list[tuple[Any, list[str]]] = [(style, [])]
        for steps in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24):
            plans.append((style, ["noop"] * steps))
        for move in ("jump", "jump_left", "jump_right"):
            plans.append((style, [move]))
            plans.append((style, ["noop", move]))
            plans.append((style, ["noop", "noop", move]))
        for move in ("left", "right"):
            for steps in (2, 4, 8):
                plans.append((style, [move] * steps))
        return plans

    def beam_value(self, state: dict[str, Any]) -> float:
        return -self.progress(state) - 2.0 * self.danger_penalty(state)

    def evaluate(
        self,
        driver: Playthrough,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        plan: tuple[Any, list[str]],
        *,
        horizon: int | None = None,
        settle: int | None = None,
    ) -> float:
        style, moves = plan
        horizon = self.HORIZON if horizon is None else horizon
        settle = self.SETTLE if settle is None else settle
        start = state
        start_progress = self.progress(state)
        cur_sim = driver.sim.clone()
        cur_state = state
        prev_state = before
        cur_last = last
        old_ctx = self._ctx
        ctx = self.new_eval_context()
        self._ctx = ctx
        try:
            for step in range(horizon + settle):
                if step >= horizon and not cur_state["mario"]["jumping"]:
                    break
                self._ctx = self.observe(cur_state, prev_state, cur_last, self._ctx)
                if step < len(moves):
                    move = moves[step]
                else:
                    move = self.base_move(cur_state, prev_state, cur_last, style)
                move = self.guard(move, cur_state, prev_state, cur_last)
                cur_sim.step(ACTION_IDS[move], driver.step_frames)
                prev_state = cur_state
                cur_state = json.loads(cur_sim.state_json())
                cur_last = move
                if self.cleared(start, cur_state):
                    return 10000.0 - step
                if self.dead(start, cur_state):
                    return -self.DEATH - start_progress - (horizon + settle - step)
            return -self.progress(cur_state) - self.danger_penalty(cur_state)
        finally:
            self._ctx = old_ctx

    def choose(self, driver: Playthrough, state: dict[str, Any]) -> str:
        last = driver.last_action
        if not playing(state):
            self.before = None
            self.plan = None
            self.best_progress = None
            self.stall = 0
            return "noop"
        self._ctx = self._live_ctx
        self._live_ctx = self.observe(state, self.before, last, self._live_ctx)
        self._ctx = self._live_ctx
        if self.plan is not None and self.due > 0:
            style, moves = self.plan
            if moves:
                move = moves[0]
                self.plan = (style, moves[1:])
            else:
                move = self.base_move(state, self.before, last, style)
            move = self.guard(move, state, self.before, last)
            self.due -= 1
            self.before = state
            return move
        start_progress = self.progress(state)
        if self.best_progress is None or start_progress < self.best_progress - 0.5:
            self.best_progress = start_progress
            self.stall = 0
        else:
            self.stall += 1
        base_plan = self.default_plan(state, last)
        base_value = self.evaluate(driver, state, self.before, last, base_plan)
        if base_value > -self.DEATH:
            base_progress = -base_value
            gain = start_progress - base_progress
            if gain >= self.QUICK_PROGRESS and self.stall < self.STALL_LIMIT:
                self.plan = base_plan
                self.due = self.REPLAN
                move = self.base_move(state, self.before, last, base_plan[0])
                move = self.guard(move, state, self.before, last)
                self.before = state
                return move
            if self.stall < 4:
                self.plan = base_plan
                self.due = self.REPLAN
                move = self.base_move(state, self.before, last, base_plan[0])
                move = self.guard(move, state, self.before, last)
                self.before = state
                return move
        self.search_calls += 1
        candidates = self.plans(state, last)
        best_plan = base_plan
        best_value = base_value
        for plan in candidates[1:]:
            value = self.evaluate(driver, state, self.before, last, plan)
            if value > best_value:
                best_value, best_plan = value, plan
        if best_value <= -self.DEATH:
            depth = max(18, self.HORIZON)
            escape = self.beam_escape(driver, state, self.before, last, depth=depth, width=112)
            if not escape:
                escape = self.beam_escape(driver, state, self.before, last, depth=depth, width=192)
            if escape:
                move = escape[0]
                self.plan = ("beam", escape[1:])
                self.due = max(0, min(len(escape) - 1, 7))
                self.before = state
                return move
        self.plan = best_plan
        self.due = self.REPLAN
        style, moves = best_plan
        if moves:
            move = moves[0]
            self.plan = (style, moves[1:])
        else:
            move = self.base_move(state, self.before, last, style)
        move = self.guard(move, state, self.before, last)
        self.before = state
        return move

    def beam_escape(
        self,
        driver: Playthrough,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        *,
        depth: int = 18,
        width: int = 112,
    ) -> list[str] | None:
        """Short beam search for a safe action sequence when every short plan dies."""
        start = state
        beam: list[tuple[float, list[str], dict[str, Any], Any]] = [
            (0.0, [], state, driver.sim.clone())
        ]
        for _ in range(depth):
            nxt: list[tuple[float, list[str], dict[str, Any], Any]] = []
            for _, moves, cur_state, cur_sim in beam:
                cur_last = moves[-1] if moves else last
                cur_before = before if not moves else cur_state
                for action in ACTION_NAMES.values():
                    move = self.guard(action, cur_state, cur_before, cur_last)
                    sim = cur_sim.clone()
                    sim.step(ACTION_IDS[move], driver.step_frames)
                    st = json.loads(sim.state_json())
                    new_moves = [*moves, move]
                    if self.cleared(start, st):
                        return new_moves
                    if self.dead(start, st):
                        continue
                    value = self.beam_value(st)
                    nxt.append((value, new_moves, st, sim))
            if not nxt:
                return None
            nxt.sort(key=lambda item: item[0], reverse=True)
            seen: set[Any] = set()
            beam = []
            for item in nxt:
                st = item[2]
                mario = st["mario"]
                key = (
                    int(mario["x"]) >> 4,
                    int(mario["y"]) >> 4,
                    bool(mario["on_ladder"]),
                    bool(mario["jumping"]),
                    int(mario["jump_frames"]) // 2,
                    str(st["latched_action"]),
                    int(st["rng"]["frame_clock"]),
                    str(st["screen"]),
                    int(st.get("rivets_left", 0)),
                    int(st.get("belt_count", 0)),
                    int(st.get("lift_timer", 0)),
                )
                if key in seen:
                    continue
                seen.add(key)
                beam.append(item)
                if len(beam) >= width:
                    break
        if not beam:
            return None
        return beam[0][1]


class BarrelController(Controller):
    HORIZON = 40
    SETTLE = 10
    QUICK_PROGRESS = 4.0

    def __init__(self, scene: dict[str, Any]) -> None:
        self.set_scene(scene)
        super().__init__()

    def set_scene(self, scene: dict[str, Any]) -> None:
        self.map = BarrelMap(scene)

    def reset(self) -> None:
        if hasattr(self, "map"):
            super().reset()

    def progress(self, state: dict[str, Any]) -> float:
        return self.map.frames_left(state)

    def beam_value(self, state: dict[str, Any]) -> float:
        x, y = mario_px(state)
        mario = state["mario"]
        if mario["on_ladder"]:
            ladder = self.map.ladder_at(x, y)
            if ladder is not None:
                progress = min(
                    2.5 * max(0, y - ladder["top_y"])
                    + self.map.cost_of(ladder["upper"], ladder["x"]),
                    2.5 * max(0, ladder["bottom_y"] - y)
                    + self.map.cost_of(ladder["lower"], ladder["x"]),
                )
            else:
                progress = max(0, y - 48) * 2.0
        else:
            girder = self.map.girder_at(x, y)
            if girder == self.map.top_girder or y <= self.map.goal_y:
                progress = 0.0
            else:
                surface = self.map.surface_at_girder(girder, x)
                progress = (
                    self.map.cost_of(girder, x)
                    + max(0, y - (surface if surface is not None else y)) * 2.5
                )
        danger = 0.0
        for barrel in state.get("barrels", []):
            if int(barrel["status"]) != 1:
                continue
            bx = int(barrel["x"]) >> 8
            by = int(barrel["y"]) >> 8
            vertical = max(0, abs(by - y) - 6)
            dist = abs(bx - x) + 2 * vertical
            if dist < 60:
                danger += 60 - dist
        return -progress - 1.5 * danger

    def danger_penalty(self, state: dict[str, Any]) -> float:
        x, y = mario_px(state)
        penalty = 0.0
        for barrel in state.get("barrels", []):
            if int(barrel["status"]) != 1:
                continue
            bx = int(barrel["x"]) >> 8
            by = int(barrel["y"]) >> 8
            near = abs(bx - x) + 2 * abs(by - y)
            penalty += max(0, 40 - near) * 0.5
        return penalty

    def default_plan(self, state: dict[str, Any], last: str) -> tuple[Any, list[str]]:
        return (26, [])

    def plans(self, state: dict[str, Any], last: str) -> list[tuple[Any, list[str]]]:
        plans: list[tuple[Any, list[str]]] = [(26, [])]
        for reach in (0, 20, 32, 38):
            plans.append((reach, []))
        for reach in (26, 32, 38):
            for steps in (1, 2, 3, 4, 6, 8, 10, 12):
                plans.append((reach, ["noop"] * steps))
        for move in ("jump", "jump_left", "jump_right"):
            for reach in (26, 32):
                plans.append((reach, [move]))
                plans.append((reach, ["noop", move]))
        for move in ("left", "right"):
            for steps in (2, 4, 8):
                plans.append((26, [move] * steps))
        for move in ("up", "down"):
            for steps in (1, 2, 4, 8, 12):
                plans.append((26, [move] * steps))
        for side in ("left", "right"):
            for steps in (1, 2, 3, 4, 6, 8, 10, 12):
                plans.append((26, [side] * steps + ["jump_" + side]))
                plans.append((26, [side] * steps + ["jump"]))
        return plans

    def base_move(
        self,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        style: Any,
    ) -> str:
        reach = int(style)
        mario = state["mario"]
        route_move = self.map.route_move(state)
        if not reach or not playing(state):
            return route_move
        x, y = mario_px(state)
        climbing = bool(mario["on_ladder"])
        jumping = bool(mario["jumping"])
        barrels = []
        prev_barrels = before.get("barrels", []) if before is not None else []
        for index, barrel in enumerate(state.get("barrels", [])):
            if int(barrel["status"]) != 1:
                continue
            bx = int(barrel["x"]) >> 8
            by = int(barrel["y"]) >> 8
            was = None
            if index < len(prev_barrels) and int(prev_barrels[index]["status"]) == 1:
                was = abs((int(prev_barrels[index]["x"]) >> 8) - x)
            barrels.append((bx, by, was))
        if not jumping:
            if climbing:
                for bx, by, _ in barrels:
                    if abs(bx - x) <= 8 and 0 < y - by < 60:
                        return "down"
            else:
                for bx, by, was in barrels:
                    if (
                        abs(by - y) <= 11
                        and abs(bx - x) <= reach
                        and (was is None or abs(bx - x) < was)
                    ):
                        return "jump_right" if bx >= x else "jump_left"
                if route_move in ("up", "down"):
                    for bx, by, _ in barrels:
                        if abs(bx - x) <= 8 and abs(by - y) <= 50 and abs(by - y) > 11:
                            return "noop"
        if jumping:
            return "noop"
        if climbing:
            return route_move
        return route_move

    def guard(
        self,
        move: str,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
    ) -> str:
        if move.startswith("jump") and last.startswith("jump"):
            return "noop"
        if move in ("left", "right") and playing(state):
            mario = state["mario"]
            if not mario["on_ladder"] and not mario["jumping"]:
                x, y = mario_px(state)
                sign = -1 if move == "left" else 1
                if self.map.surface_at_girder(self.map.girder_at(x, y), x + sign) is None:
                    return "noop"
        return move


class BarrelMap:
    """Shortest-way map for the barrel screen, built from the runtime scene geometry."""

    def __init__(self, scene: dict[str, Any]) -> None:
        self.world_left = int(scene["world_left"])
        self.world_right = int(scene["world_right"])
        self.goal_y = int(scene["barrel"]["goal_y"])
        self.girders: list[list[dict[str, int]]] = [
            list(g["segments"]) for g in scene["barrel"]["girders"]
        ]
        top_segments = [
            dict(p)
            for p in scene["platforms"]
            if int(p["y1"]) <= self.goal_y and int(p["y0"]) <= self.goal_y
        ]
        if top_segments:
            self.girders.append(top_segments)
        self.top_girder = len(self.girders) - 1
        self.ladders: list[dict[str, Any]] = []
        for ladder in scene["ladders"]:
            if ladder.get("broken"):
                continue
            lower = self._girder_for_height(int(ladder["x"]), int(ladder["bottom_y"]))
            upper = self._girder_for_height(int(ladder["x"]), int(ladder["top_y"]))
            if lower is None or upper is None or upper <= lower:
                continue
            self.ladders.append(
                {
                    "x": int(ladder["x"]),
                    "bottom_y": int(ladder["bottom_y"]),
                    "top_y": int(ladder["top_y"]),
                    "lower": lower,
                    "upper": upper,
                }
            )
        self.cost = self._dijkstra()

    @staticmethod
    def _segment_y(segments: list[dict[str, int]], x: int) -> int | None:
        for seg in segments:
            x0, x1 = int(seg["x0"]), int(seg["x1"])
            if x0 <= x <= x1:
                if x0 == x1:
                    return int(seg["y0"])
                num = (int(seg["y1"]) - int(seg["y0"])) * (x - x0)
                den = x1 - x0
                if num >= 0:
                    return int(seg["y0"]) + (num + den // 2) // den
                return int(seg["y0"]) - ((-num + den // 2) // den)
        return None

    def surface_at_girder(self, girder: int, x: int) -> int | None:
        if girder < 0 or girder >= len(self.girders):
            return None
        if x < self.world_left or x > self.world_right:
            return None
        return self._segment_y(self.girders[girder], x)

    def _girder_for_height(self, x: int, y: int) -> int | None:
        best: tuple[int, int] | None = None
        for g in range(len(self.girders)):
            surface = self.surface_at_girder(g, x)
            if surface is None:
                continue
            diff = abs(surface - y)
            if best is None or diff < best[0]:
                best = (diff, g)
        if best is None or best[0] > 2:
            return None
        return best[1]

    def girder_at(self, x: int, y: int) -> int:
        best: tuple[int, int] | None = None
        for g in range(len(self.girders)):
            surface = self.surface_at_girder(g, x)
            if surface is None:
                continue
            diff = abs(surface - y)
            if best is None or diff < best[0]:
                best = (diff, g)
        return 0 if best is None else best[1]

    def _dijkstra(self) -> dict[tuple[int, int], float]:
        nodes: set[tuple[int, int]] = set()
        for g in range(len(self.girders)):
            for x in range(self.world_left, self.world_right + 1):
                if self.surface_at_girder(g, x) is not None:
                    nodes.add((g, x))
        for ladder in self.ladders:
            x = ladder["x"]
            nodes.add((ladder["lower"], x))
            nodes.add((ladder["upper"], x))
        edges: dict[tuple[int, int], list[tuple[tuple[int, int], float]]] = {
            node: [] for node in nodes
        }
        for g, x in nodes:
            for dx in (-1, 1):
                other = (g, x + dx)
                if other in nodes:
                    edges[(g, x)].append((other, 1.5))
        for ladder in self.ladders:
            x = ladder["x"]
            low = (ladder["lower"], x)
            high = (ladder["upper"], x)
            cost = 2.5 * abs(ladder["bottom_y"] - ladder["top_y"])
            edges[low].append((high, cost))
            edges[high].append((low, cost))
        back: dict[tuple[int, int], list[tuple[tuple[int, int], float]]] = {
            node: [] for node in nodes
        }
        for node, outs in edges.items():
            for other, cost in outs:
                back[other].append((node, cost))
        dist: dict[tuple[int, int], float] = {}
        heap: list[tuple[float, tuple[int, int]]] = []
        for node in nodes:
            if node[0] == self.top_girder:
                dist[node] = 0.0
                heapq.heappush(heap, (0.0, node))
        while heap:
            d, node = heapq.heappop(heap)
            if d != dist.get(node):
                continue
            for prev, cost in back[node]:
                nd = d + cost
                if nd < dist.get(prev, float("inf")):
                    dist[prev] = nd
                    heapq.heappush(heap, (nd, prev))
        return dist

    def cost_of(self, girder: int, x: int) -> float:
        return self.cost.get((girder, x), float("inf"))

    def ladder_at(self, x: int, y: int) -> dict[str, Any] | None:
        found = None
        best = 1e9
        for ladder in self.ladders:
            if abs(x - ladder["x"]) <= 4 and ladder["top_y"] - 2 <= y <= ladder["bottom_y"] + 2:
                score = abs(y - ladder["top_y"]) + abs(y - ladder["bottom_y"])
                if score < best:
                    best, found = score, ladder
        return found

    def frames_left(self, state: dict[str, Any]) -> float:
        mario = state["mario"]
        x, y = mario_px(state)
        if mario["on_ladder"]:
            ladder = self.ladder_at(x, y)
            if ladder is None:
                return 1000.0
            up = 2.5 * max(0, y - ladder["top_y"]) + self.cost_of(ladder["upper"], ladder["x"])
            down = 2.5 * max(0, ladder["bottom_y"] - y) + self.cost_of(ladder["lower"], ladder["x"])
            return min(up, down)
        g = self.girder_at(x, y)
        if g == self.top_girder or y <= self.goal_y:
            return 0.0
        surface = self.surface_at_girder(g, x)
        if surface is None:
            return 4000.0
        return self.cost_of(g, x) + max(0, y - surface) * 2.5

    def route_move(self, state: dict[str, Any]) -> str:
        mario = state["mario"]
        if not mario["alive"]:
            return "noop"
        if mario["jumping"] or int(mario["landing"]) > 0:
            return "noop"
        x, y = mario_px(state)
        if mario["on_ladder"]:
            ladder = self.ladder_at(x, y)
            if ladder is None:
                return "up"
            up = 2.5 * max(0, y - ladder["top_y"]) + self.cost_of(ladder["upper"], ladder["x"])
            down = 2.5 * max(0, ladder["bottom_y"] - y) + self.cost_of(ladder["lower"], ladder["x"])
            return "up" if up <= down else "down"
        g = self.girder_at(x, y)
        if g == self.top_girder or y <= self.goal_y:
            return "noop"
        here = self.cost_of(g, x)
        for ladder in self.ladders:
            dx = x - ladder["x"]
            if not (-3 <= dx <= 4):
                continue
            if ladder["lower"] == g and y > ladder["top_y"] and y <= ladder["bottom_y"] + 2:
                cost = 2.5 * abs(ladder["bottom_y"] - ladder["top_y"]) + self.cost_of(
                    ladder["upper"], ladder["x"]
                )
                if cost <= here + 6:
                    return "up"
            if ladder["upper"] == g and y >= ladder["top_y"] - 2 and y < ladder["bottom_y"]:
                cost = 2.5 * abs(ladder["bottom_y"] - ladder["top_y"]) + self.cost_of(
                    ladder["lower"], ladder["x"]
                )
                if cost <= here + 6:
                    return "down"
        left = self.cost_of(g, x - 1)
        right = self.cost_of(g, x + 1)
        if right < left:
            return "right"
        if left < right:
            return "left"
        return "noop"


class RivetController(Controller):
    HORIZON = 40
    SETTLE = 15
    QUICK_PROGRESS = 4.0
    PLAIN_STYLE = ("jump", 26, None)

    def __init__(self) -> None:
        super().__init__()
        from killscreen import dkong_rivet_route

        self.route = dkong_rivet_route

    def progress(self, state: dict[str, Any]) -> float:
        if int(state.get("rivets_left", 0)) <= 0:
            return 0.0
        return float(self.route.frames_left(self.adapted(state)))

    def beam_value(self, state: dict[str, Any]) -> float:
        x, y = mario_px(state)
        mask = sum(
            1 << index for index, present in enumerate(state.get("rivet_present", [])) if present
        )
        floor = self.route.floor_at(y)
        progress = float(self.route.floor_cost(floor, x, mask))
        if state["mario"]["on_ladder"]:
            progress = min(
                progress,
                float(self.route.floor_cost(min(floor + 1, 4), x, mask)),
            )
        danger = 0.0
        for fire in state.get("fireballs", []):
            if int(fire["status"]) != 1:
                continue
            dist = abs(int(fire["x"]) - x) + 2 * abs(int(fire["y"]) - y)
            if dist < 60:
                danger += 60 - dist
        return -progress - 2.0 * danger

    def danger_penalty(self, state: dict[str, Any]) -> float:
        adapted = self.adapted(state)
        x, y = adapted["mario_x"], adapted["mario_y"]
        fires = [
            (adapted[f"fireball_{i}_x"], adapted[f"fireball_{i}_y"])
            for i in range(5)
            if adapted.get(f"fireball_{i}_status")
        ]
        if not fires:
            return 0.0
        nearest = min(abs(fx - x) + 2 * abs(fy - y) for fx, fy in fires)
        return max(0, 40 - nearest) * 0.5

    def default_plan(self, state: dict[str, Any], last: str) -> tuple[Any, list[str]]:
        return (self.PLAIN_STYLE, [])

    def base_move(
        self,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        style: Any,
    ) -> str:
        how, reach, goal = style
        adapted = self.adapted(state)
        adapted_before = self.adapted(before) if before is not None else None
        return self.route.walk(adapted, adapted_before, (how, reach), goal)

    def guard(
        self,
        move: str,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
    ) -> str:
        adapted = self.adapted(state)
        adapted_before = self.adapted(before) if before is not None else None
        return self.route.guard(move, adapted, adapted_before, last, self.route.NARROW)

    def plans(self, state: dict[str, Any], last: str) -> list[tuple[Any, list[str]]]:
        present = [i for i in range(8) if state["rivet_present"][i]]
        plans: list[tuple[Any, list[str]]] = [(self.PLAIN_STYLE, [])]
        styles = (
            ("on", 0, None),
            ("wait", 36, None),
            ("wait", 50, None),
            ("flee", 36, None),
            ("flee", 50, None),
            ("jump", 20, None),
            ("jump", 32, None),
        )
        for style in styles:
            plans.append((style, []))
        for goal in present:
            plans.append((("jump", 26, goal), []))
            plans.append((("wait", 40, goal), []))
        for steps in (1, 2, 3, 4, 6, 8, 10):
            plans.append((self.PLAIN_STYLE, ["noop"] * steps))
        for move in ("jump", "jump_left", "jump_right"):
            plans.append((self.PLAIN_STYLE, [move]))
            plans.append((self.PLAIN_STYLE, ["noop", move]))
        for side in ("left", "right"):
            for steps in (1, 2, 3, 4, 6, 8, 10, 12):
                plans.append((self.PLAIN_STYLE, [side] * steps + ["jump_" + side]))
                plans.append((self.PLAIN_STYLE, [side] * steps + ["jump"]))
        for move in ("up", "down"):
            for steps in (1, 2, 4, 8, 12):
                plans.append((self.PLAIN_STYLE, [move] * steps))
        rng = random.Random(int(state["frame"]) * 131 + int(state["level"]))
        pool = ("left", "right", "noop", "up", "down", "jump", "jump_left", "jump_right")
        style_pool = (("jump", 26), ("wait", 40), ("flee", 40), ("on", 0))
        for _ in range(10):
            seq: list[str] = []
            for _ in range(rng.randint(1, 3)):
                move = rng.choice(pool)
                seq += [move] * rng.randint(1, 8)
            how, reach = rng.choice(style_pool)
            goal = rng.choice(present) if present and rng.random() < 0.4 else None
            plans.append(((how, reach, goal), seq))
        return plans


class ConveyorController(Controller):
    HORIZON = 40
    SETTLE = 10
    QUICK_PROGRESS = 4.0
    DEFAULT_STYLE = ("jump", 26, 0)

    def __init__(self) -> None:
        super().__init__()
        from killscreen import dkong_conveyor_route

        self.route = dkong_conveyor_route
        self.map_cost = self._build_map()

    def _build_map(self) -> dict[tuple[str, int], float]:
        route = self.route
        nodes: set[tuple[str, int]] = set()
        for name, (_, low, high) in route.FLOORS.items():
            for x in range(low, high + 1):
                nodes.add((name, x))
        edges: dict[tuple[str, int], list[tuple[tuple[str, int], float]]] = {
            node: [] for node in nodes
        }
        for name, (_, low, high) in route.FLOORS.items():
            for x in range(low, high + 1):
                for dx in (-1, 1):
                    other = (name, x + dx)
                    if other in nodes:
                        edges[(name, x)].append((other, route.WALK))
        for at, foot, top in route.LADDERS:
            if (foot, at) in nodes and (top, at) in nodes:
                cost = route.CLIMB * abs(route.FLOORS[foot][0] - route.FLOORS[top][0])
                edges[(foot, at)].append(((top, at), cost))
                edges[(top, at)].append(((foot, at), cost))
        jump_links = (
            ("F2a", 66, "F2b", 87),
            ("F2b", 87, "F2a", 66),
            ("F2b", 82, "F2a", 61),
            ("F2a", 61, "F2b", 82),
            ("F2b", 166, "F2c", 187),
            ("F2c", 187, "F2b", 166),
            ("F2b", 165, "F2c", 186),
            ("F2c", 186, "F2b", 165),
        )
        for foot, fx, top, tx in jump_links:
            if (foot, fx) in nodes and (top, tx) in nodes:
                edges[(foot, fx)].append(((top, tx), route.JUMP_FRAMES))
        back: dict[tuple[str, int], list[tuple[tuple[str, int], float]]] = {
            node: [] for node in nodes
        }
        for node, outs in edges.items():
            for other, cost in outs:
                back[other].append((node, cost))
        dist: dict[tuple[str, int], float] = {}
        heap: list[tuple[float, tuple[str, int]]] = []
        for node in nodes:
            if node[0] == "TOP":
                dist[node] = 0.0
                heapq.heappush(heap, (0.0, node))
        while heap:
            d, node = heapq.heappop(heap)
            if d != dist.get(node):
                continue
            for prev, cost in back[node]:
                nd = d + cost
                if nd < dist.get(prev, float("inf")):
                    dist[prev] = nd
                    heapq.heappush(heap, (nd, prev))
        return dist

    def progress(self, state: dict[str, Any]) -> float:
        x, y = mario_px(state)
        floor = self.route.floor_at(x, y)
        if floor is not None:
            return float(self.map_cost.get((floor, x), 1500.0))
        best_floor = None
        best_dy = 10_000
        for name, (at, low, high) in self.route.FLOORS.items():
            if low <= x <= high:
                dy = abs(at - y)
                if dy < best_dy:
                    best_dy, best_floor = dy, name
        if best_floor is not None:
            return float(self.map_cost.get((best_floor, x), 1500.0))
        return max(0, y - 80) * 2.0

    def beam_value(self, state: dict[str, Any]) -> float:
        x, y = mario_px(state)
        progress = self.progress(state)
        danger = 0.0
        for fire in state.get("fireballs", []):
            if int(fire["status"]) != 1 or fire.get("emerging"):
                continue
            dist = abs(int(fire["x"]) - x) + 2 * abs(int(fire["y"]) - y)
            if dist < 60:
                danger += 60 - dist
        for pie in state.get("pies", []):
            if int(pie["status"]) != 1:
                continue
            dist = abs(int(pie["x"]) - x) + 2 * abs(int(pie["y"]) - y)
            if dist < 60:
                danger += (60 - dist) * 0.5
        return -progress - 2.0 * danger

    def danger_penalty(self, state: dict[str, Any]) -> float:
        adapted = self.adapted(state)
        x, y = adapted["mario_x"], adapted["mario_y"]
        penalty = 0.0
        for i in range(5):
            if adapted.get(f"fireball_{i}_status"):
                dist = abs(adapted[f"fireball_{i}_x"] - x) + 2 * abs(adapted[f"fireball_{i}_y"] - y)
                if dist < 60:
                    penalty += 60 - dist
        for i in range(6):
            if adapted.get(f"pie_{i}_status"):
                dist = abs(adapted[f"pie_{i}_x"] - x) + 2 * abs(adapted[f"pie_{i}_y"] - y)
                if dist < 60:
                    penalty += (60 - dist) * 0.5
        return penalty

    def default_plan(self, state: dict[str, Any], last: str) -> tuple[Any, list[str]]:
        return (self.DEFAULT_STYLE, [])

    def base_move(
        self,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        style: Any,
    ) -> str:
        how, reach, second = style
        adapted = self.adapted(state)
        adapted_before = self.adapted(before) if before is not None else None
        move = self.route.way_on(adapted, bool(second))
        if how == "route" or adapted["mario_jumping"]:
            return move
        x, y = adapted["mario_x"], adapted["mario_y"]
        if adapted["mario_on_ladder"]:
            above = any(
                adapted.get(f"fireball_{i}_status")
                and abs(adapted[f"fireball_{i}_x"] - x) <= 10
                and 0 < y - adapted[f"fireball_{i}_y"] <= 30
                for i in range(5)
            )
            return "down" if above and how != "on" else move
        if move == "up":
            blocked = any(
                adapted.get(f"fireball_{i}_status")
                and abs(adapted[f"fireball_{i}_x"] - x) <= 12
                and 0 < y - adapted[f"fireball_{i}_y"] <= 60
                for i in range(5)
            )
            if blocked:
                return "noop"
        elif move == "down":
            blocked = any(
                adapted.get(f"fireball_{i}_status")
                and abs(adapted[f"fireball_{i}_x"] - x) <= 12
                and 0 < adapted[f"fireball_{i}_y"] - y <= 60
                for i in range(5)
            )
            if blocked:
                return "noop"
        if adapted_before is not None:
            for i in range(6):
                if not adapted.get(f"pie_{i}_status") or not adapted_before.get(f"pie_{i}_status"):
                    continue
                pie_x, pie_y = adapted[f"pie_{i}_x"], adapted[f"pie_{i}_y"]
                away = pie_x - x
                if 0 <= pie_y - y <= 8:
                    prev_x = adapted_before[f"pie_{i}_x"]
                    nearing = (pie_x - prev_x) * away < 0
                    if nearing and 17 <= abs(away) <= 24:
                        return "jump_right" if away > 0 else "jump_left"
        if how in ("on",):
            return move
        for i in range(5):
            if not adapted.get(f"fireball_{i}_status"):
                continue
            fire_x, fire_y = adapted[f"fireball_{i}_x"], adapted[f"fireball_{i}_y"]
            away = fire_x - x
            if abs(fire_y - y) > 14:
                continue
            side, other = ("right", "left") if away >= 0 else ("left", "right")
            was = None
            if adapted_before is not None and adapted_before.get(f"fireball_{i}_status"):
                was = abs(adapted_before[f"fireball_{i}_x"] - adapted_before["mario_x"])
            nearing = was is None or abs(away) < was
            if how == "jump" and nearing and 18 <= abs(away) <= max(reach, 28):
                return "jump_" + side
            if how == "flee" and abs(away) <= reach:
                return other
            if how == "wait" and abs(away) <= reach and move.endswith(side):
                return "noop"
        return move

    def guard(
        self,
        move: str,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
    ) -> str:
        return self.route.guard(move, self.adapted(state), last)

    def plans(self, state: dict[str, Any], last: str) -> list[tuple[Any, list[str]]]:
        plans: list[tuple[Any, list[str]]] = [(self.DEFAULT_STYLE, [])]
        styles = (
            ("route", 0, 0),
            ("route", 0, 1),
            ("jump", 20, 0),
            ("jump", 32, 0),
            ("jump", 26, 1),
            ("wait", 30, 0),
            ("wait", 45, 0),
            ("flee", 36, 0),
            ("flee", 50, 0),
        )
        for style in styles:
            plans.append((style, []))
        for steps in (1, 2, 3, 4, 6, 8, 10, 12):
            plans.append((self.DEFAULT_STYLE, ["noop"] * steps))
        for move in ("jump", "jump_left", "jump_right"):
            plans.append((self.DEFAULT_STYLE, [move]))
            plans.append((self.DEFAULT_STYLE, ["noop", move]))
        for move in ("left", "right"):
            for steps in (2, 4, 8):
                plans.append((self.DEFAULT_STYLE, [move] * steps))
        for move in ("up", "down"):
            for steps in (1, 2, 4, 8, 12):
                plans.append((self.DEFAULT_STYLE, [move] * steps))
        for side in ("left", "right"):
            for steps in (1, 2, 3, 4, 6, 8, 10, 12):
                plans.append((self.DEFAULT_STYLE, [side] * steps + ["jump_" + side]))
                plans.append((self.DEFAULT_STYLE, [side] * steps + ["jump"]))
        return plans


class ElevatorController(Controller):
    HORIZON = 40
    SETTLE = 8
    QUICK_PROGRESS = 4.0
    DEFAULT_STYLE = ("pass", 0, 0, True)
    GATE_HORIZON = 90
    GATE_SETTLE = 15
    GATE_REPEAT = 4

    def __init__(self) -> None:
        from killscreen import dkong_elevator_crossing, dkong_elevator_route

        self.route = dkong_elevator_route
        self.crossing_class = dkong_elevator_crossing.Crossing
        super().__init__()

    def reset(self) -> None:
        super().reset()
        self.gate_timer = 0

    def dead(self, start: dict[str, Any], state: dict[str, Any]) -> bool:
        if super().dead(start, state):
            return True
        mario = state["mario"]
        x, y = mario_px(state)
        if (
            mario["on_lift"]
            and not mario["jumping"]
            and not mario["on_ladder"]
            and x < 87
            and y < 115
        ):
            return True
        return False

    def _gate_center(self, state: dict[str, Any]) -> int | None:
        mario = state["mario"]
        if mario["on_ladder"] or mario["jumping"] or mario["on_lift"] or int(mario["landing"]) > 0:
            return None
        x, y = mario_px(state)
        if y == 184 and 21 <= x <= 43:
            return 32
        if y == 176 and 220 <= x <= 234:
            return 227
        return None

    def choose(self, driver: Playthrough, state: dict[str, Any]) -> str:
        if playing(state):
            center = self._gate_center(state)
            if center is not None:
                last = driver.last_action
                self._ctx = self._live_ctx
                self._live_ctx = self.observe(state, self.before, last, self._live_ctx)
                self._ctx = self._live_ctx
                wait = False
                if self.gate_timer > 0:
                    self.gate_timer -= 1
                    wait = True
                else:
                    base_plan = self.default_plan(state, last)
                    value = self.evaluate(
                        driver,
                        state,
                        self.before,
                        last,
                        base_plan,
                        horizon=self.GATE_HORIZON,
                        settle=self.GATE_SETTLE,
                    )
                    if value <= -self.DEATH:
                        wait = True
                        self.gate_timer = self.GATE_REPEAT
                if wait:
                    x, _ = mario_px(state)
                    move = "noop" if abs(x - center) <= 2 else ("right" if x < center else "left")
                    move = self.guard(move, state, self.before, last)
                    self.before = state
                    return move
        return super().choose(driver, state)

    def new_eval_context(self) -> Any:
        return self.crossing_class()

    def observe(
        self,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        ctx: Any,
    ) -> Any:
        adapted = self.adapted(state)
        worths = ctx.worths(adapted, last)
        ctx.cached_frame = int(state["frame"])
        ctx.cached_worths = worths
        return ctx

    def progress(self, state: dict[str, Any]) -> float:
        return float(self.route.frames_left(self.adapted(state)))

    def beam_value(self, state: dict[str, Any]) -> float:
        x, y = mario_px(state)
        progress = max(0, y - 48) * 2.0
        mario = state["mario"]
        if mario["on_lift"] and not mario["jumping"] and x < 87 and y < 115:
            progress += 2000.0
        danger = 0.0
        for fire in state.get("fireballs", []):
            if int(fire["status"]) != 1:
                continue
            dist = abs(int(fire["x"]) - x) + 2 * abs(int(fire["y"]) - y)
            if dist < 60:
                danger += 60 - dist
        for spring in state.get("springs", []):
            if int(spring["status"]) != 1:
                continue
            sx = int(spring["x"])
            if sx >= 240:
                continue
            dist = abs(sx - x) + 2 * abs(int(spring["y"]) - y)
            if dist < 60:
                danger += 60 - dist
        return -progress - 2.0 * danger

    def danger_penalty(self, state: dict[str, Any]) -> float:
        adapted = self.adapted(state)
        x, y = adapted["mario_x"], adapted["mario_y"]
        penalty = 0.0
        for i in range(5):
            if adapted.get(f"fireball_{i}_status"):
                dist = abs(adapted[f"fireball_{i}_x"] - x) + 2 * abs(adapted[f"fireball_{i}_y"] - y)
                if dist < 60:
                    penalty += 60 - dist
        for i in range(10):
            if adapted.get(f"spring_{i}_status"):
                sx = adapted[f"spring_{i}_x"]
                if sx >= 240:
                    continue
                dist = abs(sx - x) + 2 * abs(adapted[f"spring_{i}_y"] - y)
                if dist < 60:
                    penalty += 60 - dist
        return penalty

    def default_plan(self, state: dict[str, Any], last: str) -> tuple[Any, list[str]]:
        return (self.DEFAULT_STYLE, [])

    def base_move(
        self,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
        style: Any,
    ) -> str:
        how, reach, late, use_crossing = style
        if use_crossing and int(state["level"]) >= 4:
            ctx = self._ctx
            if ctx is not None and getattr(ctx, "cached_frame", None) == int(state["frame"]):
                worths = getattr(ctx, "cached_worths", None)
                if worths:
                    return max(worths, key=worths.__getitem__)
        adapted = self.adapted(state)
        adapted_before = self.adapted(before) if before is not None else None
        x, y = adapted["mario_x"], adapted["mario_y"]
        climbing = bool(adapted["mario_on_ladder"])
        jumping = bool(adapted["mario_jumping"])
        move = self.route.next_move(
            adapted,
            adapted_before,
            late=int(late),
            mind_fire=(how == "pass"),
        )
        if how in ("on", "pass") or jumping:
            return move
        if climbing:
            for index in range(5):
                if not adapted.get(f"fireball_{index}_status"):
                    continue
                fx = adapted[f"fireball_{index}_x"]
                fy = adapted[f"fireball_{index}_y"]
                if abs(fx - x) <= 24 and abs(fy - y) <= 36:
                    if move == "up" and fy < y - 1:
                        return "down"
                    if move == "down" and fy > y + 1:
                        return "up"
            return move
        if move.startswith("jump_") and how != "jump":
            land = x + (self.route.JUMP if move == "jump_right" else -self.route.JUMP)
            for index in range(5):
                if not adapted.get(f"fireball_{index}_status"):
                    continue
                fx = adapted[f"fireball_{index}_x"]
                fy = adapted[f"fireball_{index}_y"]
                if abs(fx - land) <= 20 and abs(fy - y) <= 20:
                    return "noop"
        for index in range(5):
            if not adapted.get(f"fireball_{index}_status"):
                continue
            fx = adapted[f"fireball_{index}_x"]
            fy = adapted[f"fireball_{index}_y"]
            if abs(fy - y) > 14 or abs(fx - x) > reach:
                continue
            side, other = ("right", "left") if fx >= x else ("left", "right")
            if how == "jump":
                if adapted_before is None or not adapted_before.get(f"fireball_{index}_status"):
                    return "jump_" + side
                if abs(fx - x) < abs(
                    adapted_before[f"fireball_{index}_x"] - adapted_before["mario_x"]
                ):
                    return "jump_" + side
            elif how == "flee":
                return other
            elif move.endswith(side):
                return "noop"
        return move

    def guard(
        self,
        move: str,
        state: dict[str, Any],
        before: dict[str, Any] | None,
        last: str,
    ) -> str:
        return self.route.guard(move, self.adapted(state), last)

    def plans(self, state: dict[str, Any], last: str) -> list[tuple[Any, list[str]]]:
        plans: list[tuple[Any, list[str]]] = [(self.DEFAULT_STYLE, [])]
        styles = (
            ("pass", 0, 6, True),
            ("pass", 0, 12, True),
            ("on", 0, 0, True),
            ("jump", 20, 0, True),
            ("jump", 26, 0, True),
            ("jump", 32, 0, True),
            ("wait", 30, 0, True),
            ("wait", 45, 0, True),
            ("flee", 36, 0, True),
            ("flee", 50, 0, True),
            ("pass", 0, 0, False),
            ("on", 0, 0, False),
        )
        for style in styles:
            plans.append((style, []))
        for steps in (1, 2, 3, 4, 6, 8, 10, 12):
            plans.append((self.DEFAULT_STYLE, ["noop"] * steps))
        for move in ("jump", "jump_left", "jump_right"):
            plans.append((self.DEFAULT_STYLE, [move]))
            plans.append((self.DEFAULT_STYLE, ["noop", move]))
        for move in ("left", "right"):
            for steps in (2, 4, 8):
                plans.append((self.DEFAULT_STYLE, [move] * steps))
        for move in ("up", "down"):
            for steps in (1, 2, 4, 8, 12):
                plans.append((self.DEFAULT_STYLE, [move] * steps))
        return plans


def default_controllers() -> dict[str, Any]:
    # The barrel controller needs its scene; Playthrough installs it on first use.
    return {
        "rivets": RivetController(),
        "conveyors": ConveyorController(),
        "elevators": ElevatorController(),
    }


def run_playthrough(
    barrel_scene: str | Path,
    *,
    max_frames: int = 5_000_000,
    stop_after_level: int | None = None,
    step_frames: int = 4,
    start: tuple[str, int, int] = ("barrels", 1, 0),
) -> dict[str, Any]:
    """Play from level 1 screen 1 until game over or a requested level is reached."""
    driver = Playthrough(barrel_scene, step_frames=step_frames, start=start)
    state = driver.state()
    while not state["done"] and driver.frame < max_frames:
        if stop_after_level is not None and int(state["level"]) > stop_after_level:
            break
        if state["phase"] != "playing" or not bool(state["mario"]["alive"]):
            action = "noop"
        else:
            action = driver.choose_action(state)
        before_lives = int(state["lives"])
        was_timeout = bool(state.get("timeout_death"))
        info = driver.step_action(action)
        state = info.state
        if int(state["lives"]) < before_lives:
            driver.life_losses.append(
                {
                    "frame": int(state["frame"]),
                    "level": int(state["level"]),
                    "screen": str(state["screen"]),
                    "lives": int(state["lives"]),
                    "timeout": bool(state.get("timeout_death")),
                }
            )
        if state.get("timeout_death") and not was_timeout:
            driver.timeout_deaths.append(
                {
                    "frame": int(state["frame"]),
                    "level": int(state["level"]),
                    "screen": str(state["screen"]),
                }
            )
    return {
        "frames": int(state["frame"]),
        "level": int(state["level"]),
        "screen": str(state["screen"]),
        "screen_position": int(state["screen_position"]),
        "score": int(state["score"]),
        "lives": int(state["lives"]),
        "phase": str(state["phase"]),
        "done": bool(state["done"]),
        "transitions": driver.transitions,
        "life_losses": driver.life_losses,
        "timeout_deaths": driver.timeout_deaths,
        "max_level": driver.max_level,
        "kill_screen_seen": driver.kill_screen_seen,
    }
