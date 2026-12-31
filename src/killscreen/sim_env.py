"""Fast Pac-Man environment backed by the clean-room Rust rules engine.

The simulator takes a Board JSON at runtime (never committed for the real maze).
This wrapper rebuilds the same observations and info dict as KillscreenEnv for
the maze views, so policies trained against MAME can be evaluated or trained
against the simulator.  It is also a Gymnasium environment with the same
save/load state hooks as KillscreenEnv, so NearDeathStarts and PacmanLives can
wrap it directly.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from killscreen.env import PRACTICE_SLOTS, SIM_MAZE_VIEWS, resolve_game
from killscreen.pacman_turns_actions_history import (
    HISTORY,
    ActionStep,
    make_step_record,
)
from killscreen.reward import compute_reward

GHOST_NAMES = ("blinky", "pinky", "inky", "clyde")
_DIR_INDEX = {"Right": 0, "Down": 1, "Left": 2, "Up": 3}
_DIR_STATE = {"Up": 1, "Down": 2, "Left": 3, "Right": 4}


class _SimBridge:
    """State-file shim with the MameBridge save/load names NearDeathStarts uses.

    States are the simulator's own state JSON written under a session temp
    directory, never in the repository.  `save_state` snapshots immediately;
    unlike MAME there is no pending save to flush before a load or reset.
    """

    def __init__(self, env: SimPacmanEnv) -> None:
        self._env = env
        self._tmp: Path | None = None

    def _root(self) -> Path:
        if self._tmp is None:
            self._tmp = Path(tempfile.mkdtemp(prefix="killscreen_sim_"))
            (self._tmp / "state").mkdir()
        return self._tmp

    def _state_path(self, name: str) -> Path:
        return self._root() / "state" / f"{name}.sta"

    @staticmethod
    def _sidecar_path(path: Path) -> Path:
        return Path(str(path) + ".board.json")

    def save_state(self, name: str) -> None:
        if self._env._sim is None:
            raise RuntimeError("call reset() before save_state()")
        path = self._state_path(name)
        path.write_text(self._env._sim.state_json())
        # The board can change at the level-256 kill screen, so a saved state
        # carries the board JSON it was taken with.
        self._sidecar_path(path).write_text(self._env._current_board_json)

    def load_state(self, name: str) -> None:
        path = self._state_path(name)
        text = path.read_text()
        sidecar = self._sidecar_path(path)
        board_json = sidecar.read_text() if sidecar.exists() else self._env.board_json
        self._env._load_sim(board_json, text)

    def add_state(self, name: str, path: Path) -> None:
        target = self._state_path(name)
        shutil.copyfile(path, target)
        target_sidecar = self._sidecar_path(target)
        source_sidecar = self._sidecar_path(path)
        if source_sidecar.exists():
            shutil.copyfile(source_sidecar, target_sidecar)
        else:
            target_sidecar.unlink(missing_ok=True)

    def keep_state(self, name: str, path: Path) -> None:
        source = self._state_path(name)
        shutil.copyfile(source, path)
        target_sidecar = self._sidecar_path(path)
        source_sidecar = self._sidecar_path(source)
        if source_sidecar.exists():
            shutil.copyfile(source_sidecar, target_sidecar)
        else:
            target_sidecar.unlink(missing_ok=True)

    def close(self) -> None:
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None


class SimPacmanEnv(gym.Env):
    """Pac-Man env backed by `killscreen_sim.PySim`."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        board: dict[str, Any] | str | Path,
        *,
        level: int = 21,
        sticky_action_prob: float = 0.25,
        start_delay_max_frames: int = 30,
        frame_skip: int = 4,
        obs_mode: str = "maze_turns",
        max_episode_steps: int | None = None,
        random_directions: np.ndarray | list[int] | None = None,
        game: str = "pacman",
        practice_prob: float = 0.0,
        end_on_level_clear: bool = False,
    ) -> None:
        super().__init__()
        if obs_mode not in SIM_MAZE_VIEWS:
            raise ValueError(f"sim env supports maze views, not {obs_mode!r}")
        if not 0.0 <= practice_prob <= 1.0:
            raise ValueError("practice_prob must be in [0, 1]")
        self.game = resolve_game(game)
        if practice_prob > 0 and self.game.practice is None:
            raise ValueError(f"game {self.game.name!r} has no [practice] section")
        if isinstance(board, (str, Path)):
            path = Path(board)
            data = json.loads(path.read_text()) if path.exists() else json.loads(str(board))
        else:
            data = dict(board)
        if random_directions is not None:
            flat = np.asarray(random_directions).reshape(-1)
            data["random_directions"] = [int(v) & 3 for v in flat.tolist()]
        self.board = data
        self.board_json = json.dumps(data)
        self._current_board_json = self.board_json
        self._current_tiles: list[str] = []
        self._kill_screen_synced = False
        self.level = int(level)
        self.sticky_action_prob = float(sticky_action_prob)
        self.start_delay_max_frames = int(start_delay_max_frames)
        self.frame_skip = int(frame_skip)
        self.obs_mode = obs_mode
        self.max_episode_steps = max_episode_steps
        self.end_on_level_clear = bool(end_on_level_clear)
        self._base_level = 0
        self.practice_prob = float(practice_prob)
        self._practice_saves = 0
        self._practice_counts: dict[str, dict[str, int]] = {}
        self._practice_start = False
        self._apply_board(data)

        import killscreen_sim

        self._sim_class = getattr(killscreen_sim, "Sim", None) or getattr(
            killscreen_sim, "PySim", None
        )
        if self._sim_class is None:
            raise RuntimeError("killscreen_sim is not installed")
        self.action_space = spaces.Discrete(len(self.game.actions))
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(SIM_MAZE_VIEWS[obs_mode][1](self.game),),
            dtype=np.float32,
        )
        self.render_mode = None
        self._bridge = _SimBridge(self)
        self._view = None
        self._sim = None
        self._last_action = 0
        self._last_requested_action = 0
        self._last_sticky_override = False
        self._action_history: deque[ActionStep] = deque(maxlen=HISTORY)
        self._steps = 0
        self._prev_state: dict[str, int] = {}
        self._done = False

    def _apply_board(self, data: dict[str, Any]) -> None:
        tiles = list(data["tiles"])
        if tiles == self._current_tiles:
            return
        width = int(data["width"])
        height = int(data["height"])
        stride = 32
        vram = bytearray(stride * width)
        food: list[tuple[int, int]] = []
        for row in range(height):
            for col in range(width):
                tile = tiles[row * width + col]
                at = col * stride + row + 1
                if tile == "dot":
                    vram[at] = 0x10
                    food.append((row * width + col, at))
                elif tile == "energizer":
                    vram[at] = 0x14
                    food.append((row * width + col, at))
                elif tile == "floor":
                    vram[at] = 0x40
                else:
                    vram[at] = 0x00
        self._current_tiles = tiles
        self._vram = vram
        self._food = food

    def _load_sim(self, board_json: str, state_json: str) -> None:
        data = json.loads(board_json)
        sim = self._sim_class.from_json(board_json, state_json)
        self._sim = sim
        self._current_board_json = board_json
        self._apply_board(data)

    def _new_sim(self, level: int) -> Any:
        level = int(level)
        if not 1 <= level <= 256:
            raise ValueError("level must be in 1..256")
        if level <= 255:
            return self._sim_class(self.board_json, level)
        # PySim::new takes the display level as a u8, so level 256 is built
        # from a level-255 state with the raw level byte advanced to 255.
        base = self._sim_class(self.board_json, 255)
        raw = json.loads(base.state_json())
        raw["level"] = 255
        board_json = self.board_json
        data = self.board
        if "kill_screen_tiles" in data:
            data = dict(data)
            data["tiles"] = list(data["kill_screen_tiles"])
            raw["dots_eaten"] = 0
            raw["dots_remaining"] = sum(
                tile in ("dot", "energizer") for tile in data["tiles"]
            )
            raw["eaten_mask"] = []
            board_json = json.dumps(data)
            self._current_board_json = board_json
            self._apply_board(data)
        return self._sim_class.from_json(board_json, json.dumps(raw))

    def _sync_kill_screen_board(self, state: dict[str, int]) -> None:
        """Mirror the engine's level-256 tile swap into the Python VRAM."""
        if "kill_screen_tiles" not in self.board or self._kill_screen_synced:
            return
        if state.get("level") != 255:
            return
        prev = self._prev_state
        if not (
            prev.get("level") != 255
            or state.get("level_clear_age", 0) > prev.get("level_clear_age", 0)
            or state.get("level_substate") in (35, 36)
        ):
            return
        board_json = self._sim.board_json()
        data = json.loads(board_json)
        if data["tiles"] == self._current_tiles:
            return
        self._current_board_json = board_json
        self._apply_board(data)
        self._kill_screen_synced = True
        self._make_view()

    def _vram_bytes(self, state: dict[str, int]) -> bytes:
        mask = state.get("_eaten_mask", ())
        if not mask:
            return bytes(self._vram)
        vram = bytearray(self._vram)
        for index, at in self._food:
            byte = index // 8
            if byte < len(mask) and (mask[byte] >> (index % 8)) & 1:
                vram[at] = 0x40
        return bytes(vram)

    @staticmethod
    def _ghost_sprite(direction: str) -> int:
        return 4 * (32 + 2 * _DIR_INDEX.get(direction, 2))

    def _state_dict(self, raw: dict[str, Any]) -> dict[str, int]:
        pacman = raw["pacman"]
        state: dict[str, int] = {
            "pacman_x": int(pacman["x"]),
            "pacman_y": int(pacman["y"]),
            "pacman_dir": _DIR_STATE.get(pacman.get("dir"), 0),
            "pacman_desired": _DIR_STATE.get(pacman.get("desired"), 0),
            "pacman_corner_from": _DIR_STATE.get(pacman.get("corner_from"), 0),
            "pacman_pause_frames": int(pacman.get("pause_frames", 0)),
            "level": int(raw["level"]),
            "level_substate": int(raw.get("level_substate", 3)),
            "death_flag": int(raw.get("death_flag", 0)),
            "lives": int(raw["lives"]),
            "score": int(raw["score"]),
            "dots_eaten": int(raw["dots_eaten"]),
            "dots_remaining": int(raw["dots_remaining"]),
            "ghosts_eaten": int(raw.get("ghosts_eaten", 0)),
            "mode_timer": int(raw.get("mode_timer", 0)),
            "energizer_timer": int(raw.get("energizer_timer", 0)),
            "game_state": int(raw.get("game_state", 3)),
            "frame": int(raw.get("frame", 0)),
            "fruit_active": int(bool(raw.get("fruit_active", False))),
            "fruit_timer": int(raw.get("fruit_timer", 0)),
            "fruit_value": int(raw.get("fruit_value", 0)),
            "fruit_spawned": int(raw.get("fruit_spawned", 0)),
            "level_clear_age": int(raw.get("level_clear_age", 0)),
            "level_clear_intermission": int(raw.get("level_clear_intermission", 0)),
            "extra_life_awarded": int(bool(raw.get("extra_life_awarded", False))),
            "_eaten_mask": raw.get("eaten_mask", ()),
        }
        for name, ghost in zip(GHOST_NAMES, raw["ghosts"], strict=True):
            status = ghost.get("status", "Alive")
            ghost_state = {
                "Alive": 0,
                "Eyes": 1,
                "EnteringHouse": 2,
                "LeavingHouse": 3,
                "ReturningHome": 3,
            }.get(status, 0)
            frightened = bool(ghost.get("frightened", False))
            direction = ghost.get("planned_dir") or ghost.get("dir", "Left")
            sprite = int(ghost.get("sprite", self._ghost_sprite(direction)))
            state[f"{name}_x"] = int(ghost["x"])
            state[f"{name}_y"] = int(ghost["y"])
            state[f"{name}_state"] = ghost_state
            state[f"{name}_frightened"] = int(frightened)
            state[f"{name}_sprite"] = sprite
        state["pacman_sprite"] = int(raw["pacman"].get("sprite", 0))
        return state

    def _observe(self, state: dict[str, int]) -> np.ndarray:
        assert self._view is not None
        if hasattr(self._view, "last_action"):
            self._view.last_action = self._last_action
        if hasattr(self._view, "last_requested_action"):
            self._view.last_requested_action = self._last_requested_action
        if hasattr(self._view, "sticky_override"):
            self._view.sticky_override = self._last_sticky_override
        if hasattr(self._view, "history"):
            self._view.history = tuple(self._action_history)
        obs = self._view.observe(state, self._vram_bytes(state))
        if self.obs_mode == "maze_turns_actions_history_buffer_search":
            raw = self._sim.scalar_bytes(
                self._last_action, self._last_requested_action, self._last_sticky_override
            )
            return np.concatenate([obs, np.frombuffer(raw, dtype=np.float32)])
        return obs

    def _record_action_history(self, state: dict[str, int]) -> None:
        if not hasattr(self._view, "history"):
            return
        previous = self._action_history[0] if self._action_history else None
        self._action_history.appendleft(
            make_step_record(
                self._last_requested_action,
                self._last_action,
                state.get("pacman_desired", self._last_action),
                self._last_sticky_override,
                previous,
            )
        )

    def _info(self, state: dict[str, int]) -> dict[str, Any]:
        return {
            "score": state.get("score"),
            "level": state.get("level"),
            "level_display": state["level"] + self.game.level_offset if "level" in state else None,
            "lives": state.get("lives"),
            "dots_eaten": state.get("dots_eaten"),
            "dots_remaining": state.get("dots_remaining"),
            "ghosts_eaten": state.get("ghosts_eaten"),
            "game_state": state.get("game_state"),
            "level_substate": state.get("level_substate"),
            "frame": state.get("frame"),
            "fruit_active": state.get("fruit_active"),
            "fruit_value": state.get("fruit_value"),
            "level_clear_age": state.get("level_clear_age"),
            "practice_start": int(self._practice_start),
        }

    def _make_view(self) -> None:
        view_class, _, _ = SIM_MAZE_VIEWS[self.obs_mode]
        self._view = view_class(self.game, bytes(self._vram))
        if hasattr(self._view, "forget"):
            self._view.forget()

    def _begin(self) -> tuple[np.ndarray, dict[str, Any]]:
        self._make_view()
        self._last_action = 0
        self._last_requested_action = 0
        self._last_sticky_override = False
        self._action_history.clear()
        self._steps = 0
        self._done = False
        self._kill_screen_synced = bool(
            "kill_screen_tiles" in self.board
            and self._current_tiles == list(self.board["kill_screen_tiles"])
        )
        state = self._state_dict(self._sim.state())
        self._base_level = state["level"]
        obs = self._observe(state)
        self._prev_state = state
        return obs, self._info(state)

    def save_state(self, name: str) -> None:
        """Snapshot the current simulator state under the session temp directory."""
        self._bridge.save_state(name)

    def load_state(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        """Restore a saved state and begin again there, as a reset with frames=0."""
        self._bridge.load_state(name)
        return self._begin()

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        saved = options.get("state")
        self._practice_start = (
            saved is None
            and self._practice_saves > 0
            and bool(self.np_random.random() < self.practice_prob)
        )
        if saved is not None:
            self._bridge.load_state(str(saved))
            frames = int(options.get("frames", 1))
            if frames < 0:
                raise ValueError("frames must be >= 0")
            if frames:
                self._sim.step(0, frames)
            return self._begin()
        if self._practice_start:
            slots = min(self._practice_saves, PRACTICE_SLOTS)
            slot = str(self.np_random.integers(slots))
            self._bridge.load_state(slot)
            self._sim.step(0, 1)
            return self._begin()
        # KillscreenEnv under PacmanStart consumes one draw with its own delay max of 0,
        # then the start delay from the same generator.
        self.np_random.integers(0, 1)
        if self.start_delay_max_frames:
            delay = int(self.np_random.integers(0, self.start_delay_max_frames + 1))
        else:
            delay = 0
        self._current_board_json = self.board_json
        self._apply_board(self.board)
        self._sim = self._new_sim(self.level)
        if delay:
            self._sim.step(0, delay)
        return self._begin()

    def _save_practice_state(self, state: dict[str, int]) -> None:
        practice = self.game.practice
        assert practice is not None
        before, now = self._prev_state[practice.field], state[practice.field]
        if any(now <= at < before for at in practice.save_at):
            slot = str(self._practice_saves % PRACTICE_SLOTS)
            self._bridge.save_state(slot)
            self._practice_counts[slot] = {key: state[key] for key in self.game.counters}
            self._practice_saves += 1

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("call reset() before step()")
        action = int(action)
        if not 0 <= action <= 4:
            raise ValueError(f"invalid action {action!r}")
        requested = action
        if self.np_random.random() < self.sticky_action_prob:
            action = self._last_action
        self._last_requested_action = requested
        self._last_sticky_override = action != requested
        self._last_action = action
        self._sim.step(action, self.frame_skip)
        state = self._state_dict(self._sim.state())
        self._sync_kill_screen_board(state)
        reward = compute_reward(self._prev_state, state, self.game.reward)
        if self.practice_prob > 0 and not self.game.is_done(state):
            self._save_practice_state(state)
        obs = self._observe(state)
        self._record_action_history(state)
        self._steps += 1
        terminated = state["lives"] == 0 or (
            self.end_on_level_clear and state["level"] > self._base_level
        )
        truncated = bool(
            self.max_episode_steps is not None and self._steps >= self.max_episode_steps
        )
        self._prev_state = state
        self._done = terminated or truncated
        return obs, float(reward), terminated, truncated, self._info(state)

    @property
    def last_state(self) -> dict[str, int]:
        return dict(self._prev_state)

    def current_vram(self, state: dict[str, int] | None = None) -> bytes:
        """Video RAM bytes for the current state, matching the game [text] layout."""
        return self._vram_bytes(self._prev_state if state is None else state)

    def close(self) -> None:
        self._bridge.close()
        self._sim = None
        self._view = None
        super().close()
