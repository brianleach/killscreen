"""Fast Donkey Kong environment backed by the clean-room Rust rules engine.

The simulator takes a runtime scene JSON (never committed for the real game). This wrapper
exposes a Gymnasium environment with the same action order, sticky actions, start delay,
save/load hooks, flat info fields and `last_state` shape as `KillscreenEnv` for Donkey Kong.
Milestone 1 provides the canonical normalized `state` observation; per-screen views and
training wrappers are added in later milestones.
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

from killscreen.dkong_rom import with_tables
from killscreen.env import resolve_game
from killscreen.reward import compute_reward

STATE_OBS_DIM = 20

_SCREEN_IDS = {
    "synthetic": 0,
    "barrels": 1,
    "conveyors": 2,
    "elevators": 3,
    "rivets": 4,
}
_PHASE_GAME_STATE = {
    "playing": 3,
    "dying": 1,
    "screen_clear": 2,
    "game_over": 0,
}
_PHASE_OBS = {
    "playing": 0,
    "dying": 1,
    "screen_clear": 2,
    "game_over": 3,
}


class _SimBridge:
    """State-file shim with the MameBridge save/load names wrappers use.

    States are the simulator's own state JSON written under a session temp directory, never
    in the repository. `save_state` snapshots immediately; unlike MAME there is no pending
    save to flush before a load or reset.
    """

    def __init__(self, env: SimDkongEnv) -> None:
        self._env = env
        self._tmp: Path | None = None

    def _root(self) -> Path:
        if self._tmp is None:
            self._tmp = Path(tempfile.mkdtemp(prefix="killscreen_dkong_sim_"))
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
        self._env._sim = self._env._sim_class.from_json(self._env.scene_json, text)

    def add_state(self, name: str, path: Path) -> None:
        shutil.copyfile(path, self._state_path(name))

    def keep_state(self, name: str, path: Path) -> None:
        shutil.copyfile(self._state_path(name), path)

    def close(self) -> None:
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None


class SimDkongEnv(gym.Env):
    """Donkey Kong env backed by `killscreen_dkong_sim.PySim`."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scene: dict[str, Any] | str | Path,
        *,
        sticky_action_prob: float = 0.25,
        start_delay_max_frames: int = 30,
        frame_skip: int = 4,
        obs_mode: str = "state",
        max_episode_steps: int | None = None,
        game: str = "dkong",
    ) -> None:
        super().__init__()
        if obs_mode != "state":
            raise ValueError(f"sim env supports only obs_mode='state', not {obs_mode!r}")
        if not 0.0 <= sticky_action_prob <= 1.0:
            raise ValueError("sticky_action_prob must be in [0, 1]")
        if start_delay_max_frames < 0:
            raise ValueError("start_delay_max_frames must be >= 0")
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        self.game = resolve_game(game)
        if isinstance(scene, (str, Path)):
            path = Path(scene)
            data = json.loads(path.read_text()) if path.exists() else json.loads(str(scene))
        else:
            data = dict(scene)
        self.scene = with_tables(data)
        self.scene_json = json.dumps(self.scene)
        self.sticky_action_prob = float(sticky_action_prob)
        self.start_delay_max_frames = int(start_delay_max_frames)
        self.frame_skip = int(frame_skip)
        self.obs_mode = obs_mode
        self.max_episode_steps = max_episode_steps
        self.render_mode = None

        import killscreen_dkong_sim

        self._sim_class = getattr(killscreen_dkong_sim, "Sim", None) or getattr(
            killscreen_dkong_sim, "PySim", None
        )
        if self._sim_class is None:
            raise RuntimeError("killscreen_dkong_sim is not installed")
        self.action_space = spaces.Discrete(len(self.game.actions))
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(STATE_OBS_DIM,),
            dtype=np.float32,
        )
        self._bridge = _SimBridge(self)
        self._sim = None
        self._last_action = 0
        self._steps = 0
        self._prev_state: dict[str, int] = {}
        self._done = False
        self.step_states: list[dict[str, int]] = []

    def _flat_state(self, raw: dict[str, Any]) -> dict[str, int]:
        mario = raw["mario"]
        rng = raw["rng"]
        phase = str(raw["phase"])
        return {
            "frame": int(raw["frame"]),
            "score": int(raw["score"]),
            "level": int(raw["level"]),
            "lives": int(raw["lives"]),
            "screen": _SCREEN_IDS.get(str(raw["screen"]), 0),
            "screen_position": int(raw["screen_position"]),
            "bonus_start": int(raw["bonus_start"]),
            "bonus_left": int(raw["bonus_left"]),
            "difficulty": int(raw["difficulty"]),
            "game_state": _PHASE_GAME_STATE.get(phase, 0),
            "mode": 3 if phase in ("playing", "dying") else 0,
            "step": {"playing": 12, "dying": 13, "screen_clear": 22}.get(phase, 0),
            "mario_alive": int(bool(mario["alive"])),
            "mario_x": int(mario["x"]) >> 8,
            "mario_y": int(mario["y"]) >> 8,
            "mario_on_ladder": int(bool(mario["on_ladder"])),
            "mario_jumping": int(bool(mario["jumping"])),
            "mario_jump_frames": int(mario["jump_frames"]),
            "mario_past_apex": int(bool(mario["past_apex"])),
            "mario_fell": int(bool(mario["fell"])),
            "mario_landing": int(mario["landing"]),
            "mario_hammer": int(bool(mario["hammer"])),
            "frame_clock": int(rng["frame_clock"]),
            "collected": int(sum(1 for flag in raw["collected"] if flag)),
        }

    def _observe(self, raw: dict[str, Any]) -> np.ndarray:
        mario = raw["mario"]
        left = float(self.scene["world_left"])
        right = float(self.scene["world_right"])
        top = float(self.scene["world_top"])
        bottom = float(self.scene["world_bottom"])
        width = max(1.0, right - left)
        height = max(1.0, bottom - top)
        x = int(mario["x"]) / 256.0
        y = int(mario["y"]) / 256.0
        collected = raw["collected"]
        collected_share = sum(1 for flag in collected if flag) / max(1, len(collected))
        values = [
            np.clip((x - left) / width, 0.0, 1.0),
            np.clip((y - top) / height, 0.0, 1.0),
            np.clip(int(mario["vx"]) / 256.0, -1.0, 1.0),
            np.clip(int(mario["launch"]) / 512.0, -1.0, 1.0),
            1.0 if mario["facing"] == "left" else 0.0,
            1.0 if mario["on_ladder"] else 0.0,
            1.0 if mario["jumping"] else 0.0,
            min(1.0, int(mario["jump_frames"]) / 64.0),
            1.0 if mario["past_apex"] else 0.0,
            1.0 if mario["fell"] else 0.0,
            min(1.0, int(mario["landing"]) / 4.0),
            1.0 if mario["alive"] else 0.0,
            min(1.0, int(raw["score"]) / 1_000_000.0),
            min(1.0, int(raw["level"]) / 22.0),
            min(1.0, int(raw["lives"]) / 6.0),
            min(1.0, int(raw["bonus_left"]) / 100.0),
            min(1.0, int(raw["bonus_start"]) / 100.0),
            min(1.0, int(raw["difficulty"]) / 5.0),
            _PHASE_OBS.get(str(raw["phase"]), 0) / 3.0,
            collected_share,
        ]
        return np.asarray(values, dtype=np.float32)

    def _info(self, flat: dict[str, int]) -> dict[str, Any]:
        return {
            "score": flat["score"],
            "level": flat["level"],
            "level_display": flat["level"],
            "lives": flat["lives"],
            "screen": flat["screen"],
            "screen_position": flat["screen_position"],
            "bonus": flat["bonus_left"] * 100,
            "bonus_left": flat["bonus_left"],
            "difficulty": flat["difficulty"],
            "game_state": flat["game_state"],
            "level_substate": flat["step"],
            "mario_alive": flat["mario_alive"],
            "mario_x": flat["mario_x"],
            "mario_y": flat["mario_y"],
            "frame": flat["frame"],
            "practice_start": 0,
        }

    def _begin(self) -> tuple[np.ndarray, dict[str, Any]]:
        assert self._sim is not None
        raw = self._sim.state()
        flat = self._flat_state(raw)
        self._prev_state = flat
        self._steps = 0
        self._last_action = 0
        self._done = bool(raw["done"])
        self.step_states = []
        return self._observe(raw), self._info(flat)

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
        if saved is not None:
            self._bridge.load_state(str(saved))
            frames = int(options.get("frames", 0))
            if frames < 0:
                raise ValueError("frames must be >= 0")
            if frames:
                self._sim.step(0, frames)
            return self._begin()
        delay = int(self.np_random.integers(0, self.start_delay_max_frames + 1))
        self._sim = self._sim_class(self.scene_json)
        if delay:
            self._sim.step(0, delay)
        return self._begin()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        action = int(action)
        if self.np_random.random() < self.sticky_action_prob:
            action = self._last_action
        self._last_action = action
        self._sim.step(action, self.frame_skip)
        raw = self._sim.state()
        flat = self._flat_state(raw)
        reward = compute_reward(self._prev_state, flat, self.game.reward)
        obs = self._observe(raw)
        self._steps += 1
        terminated = bool(raw["done"])
        truncated = bool(
            self.max_episode_steps is not None and self._steps >= self.max_episode_steps
        )
        self._prev_state = flat
        self._done = terminated or truncated
        return obs, float(reward), terminated, truncated, self._info(flat)

    @property
    def last_state(self) -> dict[str, int]:
        return dict(self._prev_state)

    def close(self) -> None:
        self._bridge.close()
        self._sim = None
        super().close()
