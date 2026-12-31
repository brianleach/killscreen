"""Gymnasium environment built from a Killscreen game definition."""

from __future__ import annotations

import string
from collections import deque
from itertools import combinations
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from killscreen.dkong_conveyor_route import CONVEYOR_SCREEN
from killscreen.dkong_conveyor_view import ConveyorView, conveyor_feature_count
from killscreen.dkong_elevator_route import ELEVATOR_SCREEN
from killscreen.dkong_elevator_view import ElevatorView, elevator_feature_count
from killscreen.dkong_rivet_route import RIVET_SCREEN
from killscreen.dkong_rivet_view import RivetView, rivet_feature_count
from killscreen.dkong_start import BARRELS
from killscreen.dkongjr_views import JR_MODES, JrViews
from killscreen.features import (
    BARREL_VIEWS,
    DkongView,
    DkongWideView,
    MazeView,
    QbertView,
    barrel_feature_count,
    feature_count,
    qbert_feature_count,
)
from killscreen.frogger_ahead import FROGGER_VIEWS, frogger_view_size
from killscreen.frogger_view import FroggerView
from killscreen.game import FieldSpec, GameDef, SumSpec, TotalByField, load_game
from killscreen.mame import MameBridge
from killscreen.maze import dot_distance
from killscreen.pacman_ahead import AheadView, ahead_feature_count
from killscreen.pacman_turns import TurnsView, turns_feature_count
from killscreen.pacman_turns_actions import TurnsActionsView, turns_actions_feature_count
from killscreen.pacman_turns_actions_history import (
    HISTORY,
    ActionStep,
    TurnsActionsHistoryView,
    make_step_record,
    turns_actions_history_feature_count,
)
from killscreen.pacman_turns_buffer import (
    TurnsActionsHistoryBufferGridView,
    TurnsActionsHistoryBufferLevelView,
    TurnsActionsHistoryBufferMameView,
    TurnsActionsHistoryBufferSearchView,
    TurnsActionsHistoryBufferView,
    TurnsActionsHistoryBufferZeroView,
    turns_actions_history_buffer_feature_count,
    turns_actions_history_buffer_grid_feature_count,
    turns_actions_history_buffer_level_feature_count,
    turns_actions_history_buffer_search_feature_count,
)
from killscreen.pacman_turns_fake import TurnsFakeView, turns_fake_feature_count
from killscreen.pacman_turns_plus import TurnsPlusView, turns_plus_feature_count
from killscreen.reward import compute_reward
from killscreen.text import action_prompt

_ROT_K = {0: 0, 90: -1, 180: 2, 270: 1}
# Saved states kept per environment; the oldest is overwritten first.
PRACTICE_SLOTS = 40
# Each with the size of its view and, if it needs one, a RAM field that only Pac-Man's file has.
MAZE_VIEWS = {
    "maze": (MazeView, feature_count, None),
    "maze_ahead": (AheadView, ahead_feature_count, "mode_timer"),
    "maze_turns": (TurnsView, turns_feature_count, "blinky_sprite"),
    "maze_turns_actions": (TurnsActionsView, turns_actions_feature_count, "blinky_sprite"),
    "maze_turns_actions_history": (
        TurnsActionsHistoryView,
        turns_actions_history_feature_count,
        "blinky_sprite",
    ),
    "maze_turns_actions_history_buffer": (
        TurnsActionsHistoryBufferView,
        turns_actions_history_buffer_feature_count,
        "blinky_sprite",
    ),
    "maze_turns_actions_history_buffer_level": (
        TurnsActionsHistoryBufferLevelView,
        turns_actions_history_buffer_level_feature_count,
        "blinky_sprite",
    ),
    "maze_turns_actions_history_buffer_mame": (
        TurnsActionsHistoryBufferMameView,
        turns_actions_history_buffer_feature_count,
        "blinky_sprite",
    ),
    "maze_turns_actions_history_buffer_zero": (
        TurnsActionsHistoryBufferZeroView,
        turns_actions_history_buffer_feature_count,
        "blinky_sprite",
    ),
    "maze_turns_actions_history_buffer_grid": (
        TurnsActionsHistoryBufferGridView,
        turns_actions_history_buffer_grid_feature_count,
        "blinky_sprite",
    ),
    "maze_turns_plus": (TurnsPlusView, turns_plus_feature_count, "blinky_sprite"),
    "maze_turns_fake": (TurnsFakeView, turns_fake_feature_count, "blinky_sprite"),
}
MAZE_MODES = tuple(MAZE_VIEWS)
# The simulator's views: those above, and one whose last values only its Rust engine works out.
SIM_MAZE_VIEWS = MAZE_VIEWS | {
    "maze_turns_actions_history_buffer_search": (
        TurnsActionsHistoryBufferSearchView,
        turns_actions_history_buffer_search_feature_count,
        "blinky_sprite",
    ),
}
# Each maze view here starts with all the values of the view named before it, in order.
MAZE_VIEW_BASES = {
    "maze_ahead": "maze",
    "maze_turns": "maze",
    "maze_turns_actions": "maze_turns",
    "maze_turns_actions_history": "maze_turns_actions",
    "maze_turns_actions_history_buffer": "maze_turns_actions_history",
    "maze_turns_actions_history_buffer_level": "maze_turns_actions_history_buffer",
    "maze_turns_actions_history_buffer_grid": "maze_turns_actions_history_buffer",
    "maze_turns_actions_history_buffer_search": "maze_turns_actions_history_buffer_grid",
    "maze_turns_plus": "maze_turns",
    "maze_turns_fake": "maze_turns_plus",
}


def maze_view_extends(old_mode: str, new_mode: str) -> bool:
    """Whether every value of `old_mode` is the first value of `new_mode`, in the same order."""
    if not isinstance(old_mode, str) or not isinstance(new_mode, str):
        return False
    while new_mode != old_mode:
        base = MAZE_VIEW_BASES.get(new_mode)
        if base is None:
            return False
        new_mode = base
    return True


_BARREL_SETS = (*BARREL_VIEWS, *map("+".join, combinations(BARREL_VIEWS, 2)))
DKONG_JOINED = tuple(
    f"{barrels}+{others}{later}"
    for others in ("rivets", "elevators+rivets", "conveyors+elevators+rivets")
    for later in ("", "+later_rivets")
    for barrels in _BARREL_SETS
)
DKONG_MODES = (*BARREL_VIEWS, "rivets", "elevators", "conveyors", *DKONG_JOINED)
# The steps the views were made for, where they are not the usual 4 frames: how their games are
# recorded, trained and played. Checkpoints carry their own.
VIEW_TIMING = {mode: {"frame_skip": 5, "until_ready": True} for mode in FROGGER_VIEWS} | {
    "qbert": {"frame_skip": 4, "until_ready": True}
}
# Frames an until_ready step may take. A death, a frog home, a disc ride or a new level takes far
# fewer.
READY_LIMIT = 3600


def resolve_game(game: str | Path | GameDef) -> GameDef:
    if isinstance(game, GameDef):
        return game
    if isinstance(game, Path):
        return load_game(game)
    candidate = Path(game)
    if candidate.suffix == ".toml" or candidate.exists():
        return load_game(candidate)
    repo_games = Path(__file__).resolve().parents[2] / "games"
    path = repo_games / f"{game}.toml"
    if path.exists():
        return load_game(path)
    raise FileNotFoundError(f"no game definition named {game!r} (looked in {repo_games})")


def view_timing(obs_mode: str) -> dict[str, int | bool]:
    """The env settings that say how long a step lasts, for one obs_mode."""
    return VIEW_TIMING.get(obs_mode, {"frame_skip": 4, "until_ready": False})


def _field_max(field: FieldSpec | SumSpec) -> float:
    if isinstance(field, SumSpec):
        return sum(weight * _field_max(part) for part, weight in field.parts)
    if field.encoding == "bcd":
        value = 10 ** (2 * field.size) - 1
    else:
        value = field.decode([0xFF] * field.size) if field.mask else 2 ** (8 * field.size) - 1
    if isinstance(field.complement, TotalByField):
        value = max(value, *field.complement.values)
    elif field.complement is not None:
        value = max(value, field.complement)
    return float(value)


def _area_weights(src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
    """Source indices and weights (dst, k) that average `src` pixels into `dst`."""
    edges = np.arange(dst + 1) * src / dst
    first = np.floor(edges[:-1]).astype(np.int64)
    idx = first[:, None] + np.arange(int(np.ceil(src / dst)) + 1)
    covered = np.minimum(idx + 1, edges[1:, None]) - np.maximum(idx, edges[:-1, None])
    weights = np.clip(covered, 0.0, None) * dst / src
    return np.minimum(idx, src - 1), weights.astype(np.float32)


class KillscreenEnv(gym.Env):
    """Lockstep RL environment over stock MAME.

    Observation: grayscale, downscaled, frame-stacked pixels (stack, H, W),
    uint8 in [0, 255]. With obs_mode="pixels+ram" the observation is a Dict
    with "pixels" plus a normalized "ram" feature vector (float32 in [0, 1]).
    With obs_mode="maze" it is a float32 vector of corridor distances to dots and
    ghosts (killscreen.features), and no screen is read unless it is rendered.
    obs_mode="maze_ahead" adds how each way holds up if the ghosts keep to their rules
    (killscreen.pacman_ahead); it is for Pac-Man alone. "maze_turns" has ghosts closer to the
    real ones and counts turns missed to sticky actions (killscreen.pacman_turns).
    obs_mode="dkong" is a float32 vector of Mario's place on the way up the barrel
    screen and the barrels and fireballs near it, and reads no screen either.
    "dkong_wide" is the same with more values after those, and "dkong_levels" that with more
    again. obs_mode="rivets" is the like for the rivet screen, zeros off it, and any of the
    three with "+rivets" is a Dict of both, with whose "turn" it is: 1 the first net's, 2 the
    second's, and 0 nobody's, while the rivet screen is up and Mario cannot be moved. Two of
    them with "+rivets", the narrower first, is a Dict of all three: the second net's turn is
    the barrel screens from level 2 up, and the third's the rivets.
    obs_mode="elevators" is the like for the elevator screen, and with "+elevators+rivets" at
    the end that view is in the Dict too, and the net before the rivets' has its turn there.
    obs_mode="conveyors" and "+conveyors+elevators+rivets" do the same for the conveyor screen.
    "+later_rivets" after any of these gives the rivets from level 2 up to a net of their own,
    which sees the same view and comes last.
    obs_mode="frogger" is a float32 vector of the frog, what each hop would do, the lanes
    around it and the home bays, also without a screen. "frogger_ahead" adds what waiting and
    each hop lead to in the next second or two.
    obs_mode="qbert" is a float32 vector of what each hop would do, the enemies and the
    pyramid, also without a screen.
    obs_mode="jr_jungle", "jr_chains", "jr_springboard", "jr_later_chains" and "jr_electric" are
    float32 vectors of those screens of Donkey Kong Jr. (killscreen.dkongjr_views), zeros off
    their screen. Joined with "+" in that order, as in "jr_jungle+jr_chains", they are a Dict of
    the views and whose turn it is.
    With obs_mode="text" the observation is a compact text prompt rendered
    from RAM + video RAM for LLM distillation (see killscreen.text).

    Determinism: arcade games are deterministic given the same inputs, so by
    default sticky actions (repeat previous action with probability
    sticky_action_prob) and a randomized start delay (0..start_delay_max_frames
    frames after READY, or before the start press when the game file sets
    delay_before_start) are applied to break fixed-pattern memorization.

    until_ready=True makes a step last until the player can act again: the action for one
    ordinary step, then ordinary steps of the first action (noop), sticky actions included,
    until the game's [[ready]] conditions hold. The reward is the sum over them.

    record=PATH writes the env's first game there as a MAME input recording, played from power-on
    without the usual soft reset. A second reset raises.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(
        self,
        game: str | Path | GameDef = "pacman",
        *,
        frame_skip: int = 4,
        stack_frames: int = 4,
        obs_size: tuple[int, int] = (84, 84),
        obs_mode: str = "pixels",
        downscale: str = "area",
        sticky_action_prob: float = 0.25,
        start_delay_max_frames: int = 30,
        max_episode_steps: int | None = None,
        render_mode: str | None = None,
        include_vram: bool = False,
        practice_prob: float = 0.0,
        until_ready: bool = False,
        record: Path | None = None,
    ) -> None:
        super().__init__()
        if frame_skip < 1:
            raise ValueError("frame_skip must be >= 1")
        if stack_frames < 1:
            raise ValueError("stack_frames must be >= 1")
        modes = ("pixels", "pixels+ram", *MAZE_MODES, *DKONG_MODES, *FROGGER_VIEWS, "qbert")
        modes += (*JR_MODES, "text")
        if obs_mode not in modes:
            raise ValueError(f"obs_mode must be one of {', '.join(modes)}")
        if downscale not in ("area", "nearest"):
            raise ValueError("downscale must be 'area' or 'nearest'")
        if obs_mode == "text" and render_mode is not None:
            raise ValueError("render_mode is not available with obs_mode='text'")
        if not 0.0 <= sticky_action_prob <= 1.0:
            raise ValueError("sticky_action_prob must be in [0, 1]")
        if start_delay_max_frames < 0:
            raise ValueError("start_delay_max_frames must be >= 0")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        if not 0.0 <= practice_prob <= 1.0:
            raise ValueError("practice_prob must be in [0, 1]")
        obs_h, obs_w = obs_size
        if obs_h < 1 or obs_w < 1:
            raise ValueError("obs_size must be positive")

        self.game = resolve_game(game)
        if (obs_mode in ("text", *MAZE_MODES) or include_vram) and self.game.text is None:
            raise ValueError(f"game {self.game.name!r} has no [text] section")
        needs = MAZE_VIEWS[obs_mode][2] if obs_mode in MAZE_VIEWS else None
        if needs and needs not in self.game.ram:
            raise ValueError(f"game {self.game.name!r} has no {needs} field")
        if obs_mode in DKONG_MODES and "mario_x" not in self.game.ram:
            raise ValueError(f"game {self.game.name!r} has no mario_x field")
        if obs_mode in FROGGER_VIEWS and "frog_x" not in self.game.ram:
            raise ValueError(f"game {self.game.name!r} has no frog_x field")
        if obs_mode == "qbert" and "qbert_row" not in self.game.ram:
            raise ValueError(f"game {self.game.name!r} has no qbert_row field")
        if obs_mode in JR_MODES and "junior_x" not in self.game.ram:
            raise ValueError(f"game {self.game.name!r} has no junior_x field")
        if self.game.reward.dot_distance_scale and self.game.text is None:
            raise ValueError(f"game {self.game.name!r} needs [text] for dot_distance_scale")
        if practice_prob > 0 and self.game.practice is None:
            raise ValueError(f"game {self.game.name!r} has no [practice] section")
        if until_ready and not self.game.ready:
            raise ValueError(f"game {self.game.name!r} has no [[ready]] conditions")
        self.until_ready = until_ready
        self.practice_prob = practice_prob
        self._practice_saves = 0
        self._practice_counts: dict[str, dict[str, int]] = {}
        self._practice_start = False
        self.include_vram = include_vram
        self._last_vram: bytes | None = None
        self.frame_skip = frame_skip
        self.stack_frames = stack_frames
        self.obs_size = (obs_h, obs_w)
        self.obs_mode = obs_mode
        self._reads_screen = obs_mode.startswith("pixels") or render_mode is not None
        self._maze_view: MazeView | None = None
        self._action_history: deque[ActionStep] = deque(maxlen=HISTORY)
        # Two barrel views share one, as the narrower is the start of the wider.
        barrel_modes = [mode for mode in obs_mode.split("+") if mode in BARREL_VIEWS]
        barrel_view = BARREL_VIEWS[barrel_modes[-1]] if barrel_modes else DkongView
        self._dkong_view = (
            barrel_view(len(self.game.actions))
            if issubclass(barrel_view, DkongWideView)
            else barrel_view()
        )
        self._rivet_view = RivetView()
        self._elevator_view = ElevatorView()
        self._conveyor_view = ConveyorView()
        self._frogger_view = FROGGER_VIEWS.get(obs_mode, FroggerView)()
        self._qbert_view = QbertView()
        self._jr_views = JrViews(obs_mode) if obs_mode in JR_MODES else None
        self.downscale = downscale
        self.sticky_action_prob = sticky_action_prob
        self.start_delay_max_frames = start_delay_max_frames
        self.max_episode_steps = max_episode_steps
        # The state after every `frame_skip` frames of the last step: one, unless until_ready.
        self.step_states: list[dict[str, int]] = []
        self.render_mode = render_mode

        self._bridge = MameBridge(
            self.game.mame_set,
            draw=self._reads_screen or obs_mode == "text",
            inputs=self.game.inputs,
            axes=self.game.axes,
            blank_roms=self.game.blank_roms,
            record=record,
        )
        self._bridge.start()
        try:
            self._init_spaces()
        except Exception:
            self._bridge.close()
            raise

    def _init_spaces(self) -> None:
        info = self._bridge.info()
        if info.rotation != self.game.screen_rotation:
            raise ValueError(
                f"game definition expects rotation {self.game.screen_rotation}, "
                f"MAME reports {info.rotation}"
            )
        self._reads, _ = self.game.read_specs()
        self._state_fields = self.game.feature_fields()
        self._state_max = np.array(
            [_field_max(field) for _, field in self._state_fields], dtype=np.float32
        )

        rot = self.game.screen_rotation
        upright_h, upright_w = (
            (info.width, info.height)
            if rot in (90, 270)
            else (
                info.height,
                info.width,
            )
        )
        self._upright_size = (upright_h, upright_w)
        obs_h, obs_w = self.obs_size
        self._row_idx = np.minimum(
            ((np.arange(obs_h) + 0.5) * upright_h / obs_h).astype(np.int64), upright_h - 1
        )
        self._col_idx = np.minimum(
            ((np.arange(obs_w) + 0.5) * upright_w / obs_w).astype(np.int64), upright_w - 1
        )
        self._row_area = _area_weights(upright_h, obs_h)
        self._col_area = _area_weights(upright_w, obs_w)

        pixel_space = spaces.Box(0, 255, shape=(self.stack_frames, obs_h, obs_w), dtype=np.uint8)
        self._pixel_space = pixel_space
        self._range_read: tuple[int, int] | None = None
        if (
            self.obs_mode in ("text", *MAZE_MODES)
            or self.include_vram
            or self.game.reward.dot_distance_scale
        ):
            text = self.game.text
            assert text is not None
            self._range_read = (text.grid_address, text.vram_bytes)
        if self.obs_mode == "text":
            text = self.game.text
            assert text is not None
            max_len = text.grid_height * (text.grid_width + 1) + 512
            self.observation_space = spaces.Text(
                max_length=max_len, min_length=0, charset=string.printable
            )
        elif self.obs_mode in MAZE_MODES:
            _, count, _ = MAZE_VIEWS[self.obs_mode]
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(count(self.game),), dtype=np.float32
            )
        elif self.obs_mode in DKONG_MODES:
            actions = len(self.game.actions)
            others = {
                "rivets": rivet_feature_count(),
                "later_rivets": rivet_feature_count(),
                "elevators": elevator_feature_count(),
                "conveyors": conveyor_feature_count(),
            }
            views = {
                mode: others.get(mode) or barrel_feature_count(mode, actions)
                for mode in self.obs_mode.split("+")
            }
            boxes = {
                name: spaces.Box(-np.inf, np.inf, (size,), np.float32)
                for name, size in views.items()
            }
            both = spaces.Dict(boxes | {"turn": spaces.Box(0, len(views), (1,), np.float32)})
            self.observation_space = boxes.get(self.obs_mode, both)
        elif self.obs_mode in FROGGER_VIEWS:
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(frogger_view_size(self.obs_mode),), dtype=np.float32
            )
        elif self.obs_mode == "qbert":
            self.observation_space = spaces.Box(
                -np.inf, np.inf, shape=(qbert_feature_count(),), dtype=np.float32
            )
        elif self._jr_views:
            self.observation_space = self._jr_views.space()
        elif self.obs_mode == "pixels":
            self.observation_space = pixel_space
        else:
            self.observation_space = spaces.Dict(
                {
                    "pixels": pixel_space,
                    "ram": spaces.Box(0.0, 1.0, shape=(len(self._state_fields),), dtype=np.float32),
                }
            )
        self.action_space = spaces.Discrete(len(self.game.actions))

    # -- observation helpers ----------------------------------------------

    def _upright_rgb(self, pixels: np.ndarray) -> np.ndarray:
        img = np.rot90(pixels, k=_ROT_K[self.game.screen_rotation])
        r = ((img >> 16) & 0xFF).astype(np.uint8)
        g = ((img >> 8) & 0xFF).astype(np.uint8)
        b = (img & 0xFF).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)

    def _preprocess(self, pixels: np.ndarray) -> np.ndarray:
        img = np.rot90(pixels, k=_ROT_K[self.game.screen_rotation])
        r = (img >> 16) & 0xFF
        g = (img >> 8) & 0xFF
        b = img & 0xFF
        gray = ((r * 299 + g * 587 + b * 114) // 1000).astype(np.uint8)
        if self.downscale == "nearest":
            return gray[self._row_idx][:, self._col_idx]
        idx, weights = self._row_area
        rows = np.einsum("dkw,dk->dw", gray[idx], weights)
        idx, weights = self._col_area
        return np.rint(np.einsum("hdk,dk->hd", rows[:, idx], weights)).astype(np.uint8)

    def _ram_features(self, state: dict[str, int]) -> np.ndarray:
        raw = np.array([state[key] for key, _ in self._state_fields], dtype=np.float32)
        return np.clip(raw / self._state_max, 0.0, 1.0)

    def _obs(self) -> np.ndarray | dict[str, np.ndarray] | str:
        if self.obs_mode == "text":
            return self._text_obs
        if self.obs_mode in MAZE_MODES:
            return self._maze_obs
        if self.obs_mode in DKONG_MODES:
            return self._dkong_obs
        if self.obs_mode in FROGGER_VIEWS:
            held = self.game.actions[self._last_action].name
            return self._frogger_view.observe(self._prev_state, held)
        if self.obs_mode == "qbert":
            return self._qbert_view.observe(self._prev_state)
        if self._jr_views:
            held = self.game.actions[self._last_action].name
            return self._jr_views.observe(self._prev_state, held)
        pixels = np.stack(self._frames)
        if self.obs_mode == "pixels":
            return pixels
        return {"pixels": pixels, "ram": self._ram_features(self._prev_state)}

    def _see_barrels(self, state: dict[str, int]) -> np.ndarray:
        if isinstance(self._dkong_view, DkongWideView):
            return self._dkong_view.observe(state, self._last_action)
        return self._dkong_view.observe(state)

    def _see_dkong(self, state: dict[str, int]) -> np.ndarray | dict[str, np.ndarray]:
        modes, last = self.obs_mode.split("+"), self.game.actions[self._last_action].name
        seen = {}
        if "conveyors" in modes:
            seen["conveyors"] = self._conveyor_view.observe(state, last)
        if "elevators" in modes:
            seen["elevators"] = self._elevator_view.observe(state, last)
        if "rivets" in modes:
            seen["rivets"] = self._rivet_view.observe(state, last)
        if "later_rivets" in modes:
            # The view counts the steps it sees, so both nets get the one it gave.
            seen["later_rivets"] = seen["rivets"]
        barrel_modes = [mode for mode in modes if mode in BARREL_VIEWS]
        if barrel_modes:
            barrels, actions = self._see_barrels(state), len(self.game.actions)
            seen |= {mode: barrels[: barrel_feature_count(mode, actions)] for mode in barrel_modes}
        if len(modes) == 1:
            return seen[self.obs_mode]
        later = state["level"] > 1
        own = {
            RIVET_SCREEN: "later_rivets" if later and "later_rivets" in modes else "rivets",
            ELEVATOR_SCREEN: "elevators",
            CONVEYOR_SCREEN: "conveyors",
        }.get(state["screen"])
        if own in modes:
            turn = modes.index(own) + 1 if seen[own].any() else 0
        else:
            turn = len(barrel_modes) if later and state["screen"] == BARRELS else 1
        return seen | {"turn": np.array([turn], dtype=np.float32)}

    def _maze_observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        view = self._maze_view
        if hasattr(view, "last_action"):
            view.last_action = self._last_action
        if hasattr(view, "last_requested_action"):
            view.last_requested_action = self._last_requested_action
        if hasattr(view, "sticky_override"):
            view.sticky_override = self._last_sticky_override
        if hasattr(view, "history"):
            view.history = tuple(self._action_history)
        return view.observe(state, vram)

    def _record_action_history(self, state: dict[str, int]) -> None:
        if not hasattr(self._maze_view, "history"):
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

    def _bridge_step(
        self, action_str: str, frames: int
    ) -> tuple[list[int], np.ndarray | None, bytes | None]:
        values, pixels, vram = self._bridge.step(
            action_str,
            frames,
            reads=self._reads,
            range_read=self._range_read,
            pixels=self._reads_screen,
        )
        self._last_vram = vram
        return values, pixels, vram

    def _decode(self, values: list[int], vram: bytes | None) -> dict[str, int]:
        state = self.game.decode_state(values)
        if self.game.reward.dot_distance_scale:
            assert vram is not None
            distance = dot_distance(self.game, state, vram)
            if distance is not None:
                state["dot_distance"] = distance
        return state

    def _count(self, state: dict[str, int]) -> None:
        """Carry the [counters] over from the step before, adding what came true."""
        for key, condition in self.game.counters.items():
            began = condition.is_done(state) and not condition.is_done(self._prev_state)
            state[key] = self._prev_state[key] + began

    def _info(self, state: dict[str, int]) -> dict:
        # Flat scalars only: nested dicts make vector-env info batching slow.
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

    @property
    def last_state(self) -> dict[str, int]:
        """Full decoded RAM state from the most recent reset/step."""
        return dict(self._prev_state)

    @property
    def last_vram(self) -> bytes | None:
        """Video RAM bytes from the most recent reset/step, when fetched."""
        return self._last_vram

    # -- gym API -----------------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray | dict[str, np.ndarray], dict]:
        """With `options` the game starts from a saved state: the "state" of that name on the
        bridge, "frames" later. The [counters] then start at 0, as the state does not hold them."""
        super().reset(seed=seed)
        saved = (options or {}).get("state")
        self._practice_start = (
            saved is None
            and self._practice_saves > 0
            and self.np_random.random() < self.practice_prob
        )
        counts = dict.fromkeys(self.game.counters, 0)
        if saved is not None:
            # A load runs one frame with the input left held.
            self._bridge.step("noop", 1, pixels=False)
            self._bridge.load_state(saved)
            values, pixels, vram = self._bridge_step("noop", options["frames"])
        elif self._practice_start:
            slots = min(self._practice_saves, PRACTICE_SLOTS)
            slot = str(self.np_random.integers(slots))
            self._bridge.load_state(slot)
            counts = self._practice_counts[slot]
            values, pixels, vram = self._bridge_step("noop", 1)
        else:
            self._bridge.reset()
            s = self.game.start
            self._bridge.step("noop", s.boot_frames, pixels=False)
            self._bridge.step("coin", s.coin_frames, pixels=False)
            delay = int(self.np_random.integers(0, self.start_delay_max_frames + 1))
            before, after = (delay, 0) if s.delay_before_start else (0, delay)
            self._bridge.step("noop", s.coin_gap_frames + before, pixels=False)
            self._bridge.step("start", s.start_frames, pixels=False)
            values, pixels, vram = self._bridge_step("noop", s.ready_frames + after)
        return self._begin(values, pixels, vram, counts)

    def _begin(
        self, values: list[int], pixels: np.ndarray | None, vram: bytes | None, counts: dict
    ) -> tuple[np.ndarray | dict[str, np.ndarray], dict]:
        """Take what the bridge just read as the first state of a game."""
        state = self._decode(values, vram) | counts
        self._prev_state = state
        self._steps = 0
        self.step_states = []
        self._last_action = 0
        self._last_requested_action = 0
        self._last_sticky_override = False
        self._action_history.clear()
        if self.obs_mode == "text":
            assert vram is not None
            self._text_obs = action_prompt(self.game, state, vram)
        elif self.obs_mode in MAZE_MODES:
            assert vram is not None
            self._last_frame = pixels
            if self._maze_view is None:
                view, _, _ = MAZE_VIEWS[self.obs_mode]
                self._maze_view = view(self.game, vram)
            self._maze_view.forget()
            self._maze_obs = self._maze_observe(state, vram)
        elif self.obs_mode in DKONG_MODES:
            self._last_frame = pixels
            self._dkong_view.forget()
            self._rivet_view.forget()
            self._elevator_view.forget()
            self._conveyor_view.forget()
            self._dkong_obs = self._see_dkong(state)
        elif self.obs_mode in (*FROGGER_VIEWS, "qbert", *JR_MODES):
            self._last_frame = pixels
        else:
            assert pixels is not None
            self._last_frame = pixels
            frame = self._preprocess(pixels)
            self._frames = deque([frame] * self.stack_frames, maxlen=self.stack_frames)
        return self._obs(), self._info(state)

    def step(
        self, action: int
    ) -> tuple[np.ndarray | dict[str, np.ndarray], float, bool, bool, dict]:
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        self.step_states = []
        reward, action = 0.0, int(action)
        while True:
            advanced = self._advance(action)
            if advanced is None:
                # What it read is not the game's, so the state before it stands.
                return self._obs(), reward, True, False, self._info(self._prev_state)
            more, pixels, vram = advanced
            reward += more
            state = self._prev_state
            terminated = self.game.is_done(state)
            if not self.until_ready or terminated or self.game.is_ready(state):
                break
            if len(self.step_states) * self.frame_skip >= READY_LIMIT:
                raise RuntimeError(f"not ready after {READY_LIMIT} frames")
            action = 0
        self._steps += 1
        truncated = self.max_episode_steps is not None and self._steps >= self.max_episode_steps
        if self.obs_mode == "text":
            assert vram is not None
            self._text_obs = action_prompt(self.game, state, vram)
        elif self.obs_mode in MAZE_MODES:
            assert vram is not None and self._maze_view is not None
            self._last_frame = pixels
            self._maze_obs = self._maze_observe(state, vram)
            self._record_action_history(state)
        elif self.obs_mode in DKONG_MODES:
            self._last_frame = pixels
            self._dkong_obs = self._see_dkong(state)
        elif self.obs_mode in (*FROGGER_VIEWS, "qbert", *JR_MODES):
            self._last_frame = pixels
        else:
            assert pixels is not None
            self._last_frame = pixels
            self._frames.append(self._preprocess(pixels))
        return self._obs(), float(reward), terminated, truncated, self._info(state)

    def _advance(self, action: int) -> tuple[float, np.ndarray | None, bytes | None] | None:
        """Hold one action, or the last one when it sticks, for `frame_skip` frames. None
        when a [[broken]] condition holds after it."""
        requested = action
        if self.np_random.random() < self.sticky_action_prob:
            action = self._last_action
        self._last_requested_action = requested
        self._last_sticky_override = action != requested
        self._last_action = action
        action_str = self.game.action_input_string(self.game.actions[action].name)
        values, pixels, vram = self._bridge_step(action_str, self.frame_skip)
        state = self._decode(values, vram)
        if any(condition.is_done(state) for condition in self.game.broken):
            return None
        self._count(state)
        reward = compute_reward(self._prev_state, state, self.game.reward, steps=1)
        if self.practice_prob > 0 and not self.game.is_done(state):
            self._save_practice_state(state)
        self._prev_state = state
        self.step_states.append(state)
        return reward, pixels, vram

    def _save_practice_state(self, state: dict[str, int]) -> None:
        practice = self.game.practice
        assert practice is not None
        before, now = self._prev_state[practice.field], state[practice.field]
        if any(now <= at < before for at in practice.save_at):
            slot = str(self._practice_saves % PRACTICE_SLOTS)
            self._bridge.save_state(slot)
            self._practice_counts[slot] = {key: state[key] for key in self.game.counters}
            self._practice_saves += 1

    def render(self) -> np.ndarray:
        if self.render_mode == "rgb_array":
            return self._upright_rgb(self._last_frame)
        return None

    def close(self) -> None:
        self._bridge.close()
        super().close()
