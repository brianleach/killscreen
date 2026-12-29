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
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from killscreen.env import MAZE_VIEWS, PRACTICE_SLOTS, resolve_game
from killscreen.reward import compute_reward

GHOST_NAMES = ("blinky", "pinky", "inky", "clyde")
_DIR_INDEX = {"Right": 0, "Down": 1, "Left": 2, "Up": 3}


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

    def save_state(self, name: str) -> None:
        if self._env._sim is None:
            raise RuntimeError("call reset() before save_state()")
        self._state_path(name).write_text(self._env._sim.state_json())

    def load_state(self, name: str) -> None:
        text = self._state_path(name).read_text()
        self._env._sim = self._env._sim_class.from_json(self._env.board_json, text)

    def add_state(self, name: str, path: Path) -> None:
        shutil.copyfile(path, self._state_path(name))

    def keep_state(self, name: str, path: Path) -> None:
        shutil.copyfile(self._state_path(name), path)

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
        if obs_mode not in MAZE_VIEWS:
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
        self._build_board()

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
            shape=(MAZE_VIEWS[obs_mode][1](self.game),),
            dtype=np.float32,
        )
        self.render_mode = None
        self._bridge = _SimBridge(self)
        self._view = None
        self._sim = None
        self._last_action = 0
        self._steps = 0
        self._prev_state: dict[str, int] = {}
        self._done = False

    def _build_board(self) -> None:
        width = int(self.board["width"])
        height = int(self.board["height"])
        stride = 32
        self._vram = bytearray(stride * width)
        self._food: list[tuple[int, int]] = []
        tiles = self.board["tiles"]
        for row in range(height):
            for col in range(width):
                tile = tiles[row * width + col]
                at = col * stride + row + 1
                if tile == "dot":
                    self._vram[at] = 0x10
                    self._food.append((row * width + col, at))
                elif tile == "energizer":
                    self._vram[at] = 0x14
                    self._food.append((row * width + col, at))
                elif tile == "floor":
                    self._vram[at] = 0x40
                else:
                    self._vram[at] = 0x00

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
        state: dict[str, int] = {
            "pacman_x": int(raw["pacman"]["x"]),
            "pacman_y": int(raw["pacman"]["y"]),
            "pacman_dir": {
                "Up": 1,
                "Down": 2,
                "Left": 3,
                "Right": 4,
            }.get(raw["pacman"].get("dir"), 0),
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
        return self._view.observe(state, self._vram_bytes(state))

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
            "practice_start": int(self._practice_start),
        }

    def _make_view(self) -> None:
        view_class, _, _ = MAZE_VIEWS[self.obs_mode]
        self._view = view_class(self.game, bytes(self._vram))
        if hasattr(self._view, "forget"):
            self._view.forget()

    def _begin(self) -> tuple[np.ndarray, dict[str, Any]]:
        self._make_view()
        self._last_action = 0
        self._steps = 0
        self._done = False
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
        self._sim = self._sim_class(self.board_json, self.level)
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
        if self.np_random.random() < self.sticky_action_prob:
            action = self._last_action
        self._last_action = action
        self._sim.step(action, self.frame_skip)
        state = self._state_dict(self._sim.state())
        reward = compute_reward(self._prev_state, state, self.game.reward)
        if self.practice_prob > 0 and not self.game.is_done(state):
            self._save_practice_state(state)
        obs = self._observe(state)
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
