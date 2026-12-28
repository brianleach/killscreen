"""Fast Pac-Man environment backed by the clean-room Rust rules engine.

The simulator takes a Board JSON at runtime (never committed for the real maze).
This wrapper rebuilds the same observations and info dict as KillscreenEnv for
the maze views, so policies trained against MAME can be evaluated or trained
against the simulator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from killscreen.env import MAZE_VIEWS, resolve_game
from killscreen.reward import compute_reward

GHOST_NAMES = ("blinky", "pinky", "inky", "clyde")
_DIR_INDEX = {"Right": 0, "Down": 1, "Left": 2, "Up": 3}


class SimPacmanEnv:
    """Pac-Man env backed by `killscreen_sim.PySim`."""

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
    ) -> None:
        if obs_mode not in MAZE_VIEWS:
            raise ValueError(f"sim env supports maze views, not {obs_mode!r}")
        self.game = resolve_game(game)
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
        self._build_board()

        import killscreen_sim

        self._sim_class = getattr(killscreen_sim, "Sim", None) or getattr(
            killscreen_sim, "PySim", None
        )
        if self._sim_class is None:
            raise RuntimeError("killscreen_sim is not installed")
        self._view = None
        self._sim = None
        self._rng = np.random.default_rng()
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
            "practice_start": 0,
        }

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        self._rng = np.random.default_rng(seed)
        if self.start_delay_max_frames:
            # KillscreenEnv.reset consumes one draw with its own delay max of 0.
            self._rng.integers(0, 1)
            delay = int(self._rng.integers(0, self.start_delay_max_frames + 1))
        else:
            delay = 0
        self._sim = self._sim_class(self.board_json, self.level)
        if delay:
            self._sim.step(0, delay)
        view_class, _, _ = MAZE_VIEWS[self.obs_mode]
        self._view = view_class(self.game, bytes(self._vram))
        if hasattr(self._view, "forget"):
            self._view.forget()
        self._last_action = 0
        self._steps = 0
        self._done = False
        state = self._state_dict(self._sim.state())
        obs = self._observe(state)
        self._prev_state = state
        return obs, self._info(state)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("call reset() before step()")
        action = int(action)
        if not 0 <= action <= 4:
            raise ValueError(f"invalid action {action!r}")
        if self._rng.random() < self.sticky_action_prob:
            action = self._last_action
        self._last_action = action
        self._sim.step(action, self.frame_skip)
        state = self._state_dict(self._sim.state())
        reward = compute_reward(self._prev_state, state, self.game.reward)
        obs = self._observe(state)
        self._steps += 1
        terminated = state["lives"] == 0
        truncated = bool(
            self.max_episode_steps is not None and self._steps >= self.max_episode_steps
        )
        self._prev_state = state
        self._done = terminated or truncated
        return obs, float(reward), terminated, truncated, self._info(state)

    @property
    def last_state(self) -> dict[str, int]:
        return dict(self._prev_state)

    def close(self) -> None:
        self._sim = None
        self._view = None
