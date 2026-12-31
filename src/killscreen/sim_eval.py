"""Learned-policy evaluation and diagnostics for the Pac-Man simulator.

The evaluator plays a checkpoint through ``SimPacmanEnv`` only. It never loads
planner routes, route folders, or recorded planner actions. Real board JSON and
the frightened-turn table are runtime inputs; output paths are checked to stay
under gitignored ``runs/`` or ``data/`` (or outside the repository).

Checkpoint adapters are registered by ``meta["policy_arch"]``. Existing
``ActorCritic`` checkpoints use the default ``actor_critic`` entry. A future
recurrent checkpoint can register its own loader with ``register_policy_arch``
and implement ``PolicyAdapter.reset`` to clear hidden state between episodes.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED_MANIFEST = REPO_ROOT / "sim" / "seed_blocks.json"
GHOST_NAMES = ("blinky", "pinky", "inky", "clyde")
DIRECTION_ACTIONS = {1: "up", 2: "down", 3: "left", 4: "right"}


def parse_int_spec(spec: str) -> list[int]:
    """Parse comma lists and inclusive ranges such as ``1,3-5``."""
    values: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            values.extend(range(int(first), int(last) + 1))
        else:
            values.append(int(part))
    return values


def parse_seeds(spec: str) -> list[int]:
    return parse_int_spec(spec)


def parse_levels(spec: str) -> list[int]:
    return parse_int_spec(spec)


def load_random_directions(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray(np.load(path)).reshape(-1)


def load_seed_manifest(path: str | Path | None = None) -> dict[str, Any]:
    manifest_path = Path(path) if path is not None else DEFAULT_SEED_MANIFEST
    return json.loads(manifest_path.read_text())


def seed_block(name: str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest = manifest if manifest is not None else load_seed_manifest()
    blocks = manifest.get("blocks", {})
    if name not in blocks:
        names = ", ".join(sorted(blocks))
        raise ValueError(f"unknown seed block {name!r}; available: {names}")
    return dict(blocks[name])


def block_seeds(
    name: str,
    manifest: dict[str, Any] | None = None,
    *,
    count: int | None = None,
    allow_final: bool = False,
) -> list[int]:
    block = seed_block(name, manifest)
    if block.get("requires_confirmation") and not allow_final:
        raise ValueError(
            f"seed block {name!r} is reserved for the final test; pass --confirm-final-test"
        )
    seeds = list(range(int(block["start"]), int(block["end"]) + 1))
    if count is not None:
        if count < 0:
            raise ValueError("seed count must be nonnegative")
        seeds = seeds[:count]
    return seeds


def _overlaps(seeds: list[int], start: int, end: int) -> bool:
    return any(start <= seed <= end for seed in seeds)


def check_seed_conflicts(
    seeds: list[int],
    manifest: dict[str, Any] | None = None,
    *,
    allow_final: bool = False,
    allow_spent: bool = False,
) -> dict[str, list[int]]:
    """Return the reserved and spent blocks touched by explicit seeds.

    Raises ValueError for final-test or spent ranges unless explicitly allowed.
    """
    manifest = manifest if manifest is not None else load_seed_manifest()
    conflicts: dict[str, list[str]] = {"final_test": [], "spent": []}
    for name, block in manifest.get("blocks", {}).items():
        if block.get("requires_confirmation") and _overlaps(
            seeds, int(block["start"]), int(block["end"])
        ):
            conflicts["final_test"].append(name)
            if not allow_final:
                raise ValueError(
                    f"seeds overlap reserved final-test block {name!r}; "
                    "pass --confirm-final-test to use them"
                )
    for block in manifest.get("spent", []):
        if _overlaps(seeds, int(block["start"]), int(block["end"])):
            label = block.get("note", "spent block")
            conflicts["spent"].append(f"{int(block['start'])}-{int(block['end'])} ({label})")
            if not allow_spent:
                raise ValueError(
                    f"seeds overlap spent block {int(block['start'])}-{int(block['end'])} "
                    f"({label}); pass --allow-spent-seeds to reuse it"
                )
    return conflicts


def ensure_runtime_output(path: str | Path) -> Path:
    """Reject output paths inside the repository outside gitignored runs/ or data/."""
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(REPO_ROOT.resolve())
    except ValueError:
        return resolved
    if relative.parts[:1] not in (("runs",), ("data",)):
        raise ValueError(
            f"runtime output {path} is inside the repository; use runs/ or data/ "
            "or a path outside the repository"
        )
    return resolved


def displayed_level(info: dict[str, Any]) -> int:
    if info.get("level_display") is not None:
        return int(info["level_display"])
    return int(info["level"]) + 1


class PolicyAdapter:
    """Base interface for checkpoint adapters.

    A stateful recurrent adapter clears its hidden state in reset() and keeps it
    across act() calls within one episode.
    """

    def __init__(self, meta: dict[str, Any]) -> None:
        self.meta = dict(meta)

    def reset(self, seed: int | None = None) -> None:
        del seed

    def observe_info(self, info: dict[str, Any]) -> None:
        del info

    def act(
        self, obs: Any, *, greedy: bool, rng: np.random.Generator
    ) -> int:  # pragma: no cover - interface
        raise NotImplementedError


class ActorCriticPolicy(PolicyAdapter):
    """Adapter for the existing ``ActorCritic`` checkpoint format."""

    def __init__(self, model: Any, meta: dict[str, Any], device: str = "cpu") -> None:
        super().__init__(meta)
        self.model = model
        self.device = device

    def act(self, obs: Any, *, greedy: bool, rng: np.random.Generator) -> int:
        import torch

        with torch.no_grad():
            tensor = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            logits = self.model.actor(tensor).squeeze(0)
            if greedy:
                return int(logits.argmax(dim=-1).item())
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        probs = probs / probs.sum()
        return int(rng.choice(len(probs), p=probs))


PolicyLoader = Callable[[str, str, dict[str, Any]], PolicyAdapter]
POLICY_LOADERS: dict[str, PolicyLoader] = {}


def register_policy_arch(name: str, loader: PolicyLoader) -> None:
    """Register a checkpoint adapter loader for ``meta["policy_arch"] == name``."""
    if not name:
        raise ValueError("policy architecture name must not be empty")
    POLICY_LOADERS[name] = loader


def _load_actor_critic(path: str, device: str, meta: dict[str, Any]) -> PolicyAdapter:
    del meta
    from killscreen.ppo import load_checkpoint

    model, loaded_meta = load_checkpoint(path, device=device)
    return ActorCriticPolicy(model, loaded_meta, device=device)


register_policy_arch("actor_critic", _load_actor_critic)


class RecurrentPolicyAdapter(PolicyAdapter):
    """Adapter for recurrent PPO checkpoints, with hidden state reset per episode."""

    def __init__(
        self, model: Any, config: Any, meta: dict[str, Any], device: str = "cpu"
    ) -> None:
        super().__init__(meta)
        self.model = model
        self.config = config
        self.device = device
        self.hidden: Any = None

    def reset(self, seed: int | None = None) -> None:
        del seed
        self.hidden = self.model.initial_hidden(1, device=self.device)

    def act(self, obs: Any, *, greedy: bool, rng: np.random.Generator) -> int:
        import torch

        if self.hidden is None:
            self.reset()
        tensor = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        with torch.no_grad():
            logits, _, hidden = self.model.step(tensor, self.hidden)
            self.hidden = hidden
            logits = logits.squeeze(0)
            if greedy:
                return int(logits.argmax(dim=-1).item())
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        probs = probs / probs.sum()
        return int(rng.choice(len(probs), p=probs))


def _load_recurrent(path: str, device: str, meta: dict[str, Any]) -> PolicyAdapter:
    del meta
    from killscreen.ppo_recurrent import load_checkpoint

    model, config, loaded_meta = load_checkpoint(path, device=device)
    return RecurrentPolicyAdapter(model, config, loaded_meta, device=device)


register_policy_arch("recurrent", _load_recurrent)


class LevelSplitPolicyAdapter(PolicyAdapter):
    """Play one adapter below `split_level` and another from `split_level` up."""

    def __init__(
        self,
        early: PolicyAdapter,
        late: PolicyAdapter,
        split_level: int,
        meta: dict[str, Any] | None = None,
    ) -> None:
        for key in ("obs_mode", "obs_shape", "frame_skip", "n_actions"):
            if early.meta.get(key) != late.meta.get(key):
                raise ValueError(
                    f"level-split policies disagree on {key}: "
                    f"{early.meta.get(key)!r} vs {late.meta.get(key)!r}"
                )
        if split_level < 2:
            raise ValueError("split_level must be at least 2")
        self.early = early
        self.late = late
        self.split_level = int(split_level)
        self.current = late
        super().__init__(
            dict(meta or late.meta)
            | {"policy_arch": "level_split", "split_level": self.split_level}
        )

    def reset(self, seed: int | None = None) -> None:
        self.early.reset(seed)
        self.late.reset(seed)

    def observe_info(self, info: dict[str, Any]) -> None:
        self.early.observe_info(info)
        self.late.observe_info(info)
        if "level_display" in info or "level" in info:
            level = displayed_level(info)
            self.current = self.early if level < self.split_level else self.late

    def act(self, obs: Any, *, greedy: bool, rng: np.random.Generator) -> int:
        return self.current.act(obs, greedy=greedy, rng=rng)


def _load_level_split(path: str, device: str, meta: dict[str, Any]) -> PolicyAdapter:
    import torch

    from killscreen.ppo import ActorCritic, _space_from_meta

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    parts: dict[str, PolicyAdapter] = {}
    for name in ("early", "late"):
        part = checkpoint[name]
        part_meta = part["meta"]
        model = ActorCritic(_space_from_meta(part_meta), int(part_meta["n_actions"])).to(device)
        model.load_state_dict(part["model_state_dict"])
        model.eval()
        parts[name] = ActorCriticPolicy(model, part_meta, device=device)
    return LevelSplitPolicyAdapter(
        parts["early"], parts["late"], int(meta["split_level"]), meta
    )


register_policy_arch("level_split", _load_level_split)


class EnsemblePolicyAdapter(PolicyAdapter):
    """Average the action logits of several ActorCritic checkpoints."""

    def __init__(
        self, members: list[ActorCriticPolicy], meta: dict[str, Any] | None = None
    ) -> None:
        if not members:
            raise ValueError("an ensemble needs at least one member")
        for key in ("obs_mode", "obs_shape", "frame_skip", "n_actions"):
            if any(m.meta.get(key) != members[0].meta.get(key) for m in members):
                raise ValueError(f"ensemble members disagree on {key}")
        self.members = members
        super().__init__(
            dict(meta or members[0].meta)
            | {"policy_arch": "ensemble", "ensemble_size": len(members)}
        )

    def reset(self, seed: int | None = None) -> None:
        for member in self.members:
            member.reset(seed)

    def observe_info(self, info: dict[str, Any]) -> None:
        for member in self.members:
            member.observe_info(info)

    def act(self, obs: Any, *, greedy: bool, rng: np.random.Generator) -> int:
        import torch

        device = self.members[0].device
        with torch.no_grad():
            tensor = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=device)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            logits = torch.stack(
                [member.model.actor(tensor).squeeze(0) for member in self.members]
            ).mean(0)
            if greedy:
                return int(logits.argmax(dim=-1).item())
            probs = torch.softmax(logits, dim=-1).cpu().numpy().astype(np.float64)
        probs = probs / probs.sum()
        return int(rng.choice(len(probs), p=probs))


def _load_ensemble(path: str, device: str, meta: dict[str, Any]) -> PolicyAdapter:
    import torch

    from killscreen.ppo import ActorCritic, _space_from_meta

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    members: list[ActorCriticPolicy] = []
    for part in checkpoint["members"]:
        part_meta = part["meta"]
        model = ActorCritic(_space_from_meta(part_meta), int(part_meta["n_actions"])).to(device)
        model.load_state_dict(part["model_state_dict"])
        model.eval()
        members.append(ActorCriticPolicy(model, part_meta, device=device))
    return EnsemblePolicyAdapter(members, meta)


register_policy_arch("ensemble", _load_ensemble)


def load_policy_adapter(
    path: str | Path, device: str = "cpu"
) -> tuple[PolicyAdapter, dict[str, Any]]:
    import torch

    checkpoint = torch.load(str(path), map_location=device, weights_only=True)
    meta = checkpoint.get("meta", {})
    arch = meta.get("policy_arch", "recurrent" if meta.get("recurrent") else "actor_critic")
    loader = POLICY_LOADERS.get(arch)
    if loader is None:
        names = ", ".join(sorted(POLICY_LOADERS))
        raise ValueError(f"checkpoint {path} asks for policy_arch {arch!r}; registered: {names}")
    adapter = loader(str(path), device, meta)
    return adapter, adapter.meta


def env_config_from_meta(meta: dict[str, Any], frame_skip: int | None = None) -> dict[str, Any]:
    from killscreen.env import SIM_MAZE_VIEWS

    obs_mode = meta.get("obs_mode")
    if obs_mode not in SIM_MAZE_VIEWS:
        raise ValueError(f"simulator evaluation supports maze views, not {obs_mode!r}")
    if meta.get("until_ready"):
        raise ValueError("SimPacmanEnv does not support until_ready checkpoints")
    shape = meta.get("obs_shape")
    if not isinstance(shape, list) or len(shape) != 1:
        raise ValueError(f"checkpoint obs_shape must be a 1-D vector, got {shape!r}")
    n_actions = int(meta.get("n_actions", 5))
    if n_actions != 5:
        raise ValueError(f"Pac-Man checkpoints need 5 actions, got {n_actions}")
    skip = int(frame_skip if frame_skip is not None else meta.get("frame_skip", 4))
    return {"obs_mode": obs_mode, "frame_skip": skip, "n_actions": n_actions}


def _at_tile_center(state: dict[str, Any]) -> bool:
    return int(state.get("pacman_x", 0)) % 8 == 4 and int(state.get("pacman_y", 0)) % 8 == 4


def _ghost_diagnostics(raw_state: dict[str, Any] | None, state: dict[str, Any]) -> list[dict]:
    raw = raw_state or {}
    pacman = raw.get("pacman", {})
    px = int(pacman.get("x", state.get("pacman_x", 0)))
    py = int(pacman.get("y", state.get("pacman_y", 0)))
    ghosts_raw = raw.get("ghosts")
    out: list[dict] = []
    if isinstance(ghosts_raw, list) and len(ghosts_raw) == len(GHOST_NAMES):
        for name, ghost in zip(GHOST_NAMES, ghosts_raw, strict=True):
            out.append(
                {
                    "name": name,
                    "dx": int(ghost.get("x", 0)) - px,
                    "dy": int(ghost.get("y", 0)) - py,
                    "dir": ghost.get("dir"),
                    "planned_dir": ghost.get("planned_dir"),
                    "status": ghost.get("status"),
                    "frightened": bool(ghost.get("frightened", False)),
                }
            )
        return out
    for name in GHOST_NAMES:
        if f"{name}_x" not in state:
            continue
        out.append(
            {
                "name": name,
                "dx": int(state.get(f"{name}_x", 0)) - px,
                "dy": int(state.get(f"{name}_y", 0)) - py,
                "dir": None,
                "planned_dir": None,
                "status": int(state.get(f"{name}_state", 0)),
                "frightened": bool(state.get(f"{name}_frightened", 0)),
            }
        )
    return out


class EpisodeTracker:
    """State-transition diagnostics for one simulated episode."""

    def __init__(self, level_display: int) -> None:
        self.current_level = int(level_display)
        self.highest_level = int(level_display)
        self.level_start_step = 0
        self.level_start_lives_lost = 0
        self.level_start_deaths = 0
        self.lives_lost_total = 0
        self.death_events: list[dict[str, Any]] = []
        self.lives_lost_events: list[dict[str, Any]] = []
        self.level_clear_events: list[dict[str, Any]] = []
        self.sticky_overrides = 0
        self.played_repeats = 0
        self.turn_requests = 0
        self.sticky_turn_overrides = 0
        self.missed_turn_candidates = 0
        self.action_history: deque[dict[str, Any]] = deque(maxlen=8)
        self.sticky_history: deque[bool] = deque(maxlen=8)
        self.missed_history: deque[bool] = deque(maxlen=8)
        self.pending_death: dict[str, Any] | None = None

    def on_step(
        self,
        step: int,
        *,
        requested_action: int,
        played_action: int,
        previous_played_action: int,
        before_state: dict[str, Any],
        after_state: dict[str, Any],
        raw_state: dict[str, Any] | None = None,
        info: dict[str, Any] | None = None,
    ) -> None:
        requested = int(requested_action)
        played = int(played_action)
        previous_played = int(previous_played_action)
        raw = raw_state or {}

        sticky_override = played != requested
        if sticky_override:
            self.sticky_overrides += 1
        if played == previous_played:
            self.played_repeats += 1
        turn_requested = requested in DIRECTION_ACTIONS and requested != previous_played
        if turn_requested:
            self.turn_requests += 1
        missed_turn = False
        if turn_requested and sticky_override:
            self.sticky_turn_overrides += 1
            if _at_tile_center(before_state) and int(after_state.get("pacman_dir", 0)) != requested:
                missed_turn = True
                self.missed_turn_candidates += 1
        self.action_history.append(
            {
                "requested": requested,
                "played": played,
                "sticky_override": sticky_override,
            }
        )
        self.sticky_history.append(sticky_override)
        self.missed_history.append(missed_turn)

        before_death = int(before_state.get("death_flag", 0))
        after_death = int(after_state.get("death_flag", 0))
        before_lives = int(before_state.get("lives", 0))
        after_lives = int(after_state.get("lives", 0))

        if before_death == 0 and after_death != 0:
            pacman = raw.get("pacman", {})
            event: dict[str, Any] = {
                "step": step,
                "level": self.current_level,
                "level_substate": int(after_state.get("level_substate", 0)),
                "death_flag": after_death,
                "death_age": raw.get("death_age"),
                "death_late_slot": raw.get("death_late_slot"),
                "lives": after_lives,
                "score": int(after_state.get("score", 0)),
                "dots_eaten": int(after_state.get("dots_eaten", 0)),
                "dots_remaining": int(after_state.get("dots_remaining", 0)),
                "ghosts_eaten": int(after_state.get("ghosts_eaten", 0)),
                "pacman_x": int(after_state.get("pacman_x", 0)),
                "pacman_y": int(after_state.get("pacman_y", 0)),
                "pacman_dir": int(after_state.get("pacman_dir", 0)),
                "pacman_desired": pacman.get("desired"),
                "requested_action": requested,
                "played_action": played,
                "sticky_override": sticky_override,
                "recent_actions": list(self.action_history),
                "recent_sticky_overrides": sum(self.sticky_history),
                "recent_missed_turns": sum(self.missed_history),
                "ghosts": _ghost_diagnostics(raw_state, after_state),
            }
            self.death_events.append(event)
            self.pending_death = event

        if after_lives < before_lives:
            lost = before_lives - after_lives
            death_start = self.pending_death["step"] if self.pending_death is not None else None
            event = {
                "step": step,
                "level": self.current_level,
                "lives_before": before_lives,
                "lives_after": after_lives,
                "lives_lost": lost,
                "level_substate": int(after_state.get("level_substate", 0)),
                "death_flag": after_death,
                "death_age": raw.get("death_age"),
                "death_start_step": death_start,
                "steps_since_death": step - death_start if death_start is not None else None,
                "score": int(after_state.get("score", 0)),
                "dots_remaining": int(after_state.get("dots_remaining", 0)),
            }
            self.lives_lost_events.append(event)
            self.lives_lost_total += lost
            if self.pending_death is not None:
                self.pending_death["lives_lost_step"] = step
                self.pending_death["lives_lost_delay_steps"] = step - self.pending_death["step"]
                self.pending_death["lives_after_loss"] = after_lives
                self.pending_death = None

        after_level = (
            displayed_level(info)
            if info is not None
            else int(after_state.get("level", self.current_level - 1)) + 1
        )
        if after_level > self.current_level:
            self.level_clear_events.append(
                {
                    "step": step,
                    "from_level": self.current_level,
                    "to_level": after_level,
                    "steps_on_level": step - self.level_start_step,
                    "lives": after_lives,
                    "lives_lost_on_level": self.lives_lost_total - self.level_start_lives_lost,
                    "deaths_on_level": len(self.death_events) - self.level_start_deaths,
                    "score": int(after_state.get("score", 0)),
                    "dots_remaining": int(after_state.get("dots_remaining", 0)),
                }
            )
            self.current_level = after_level
            self.highest_level = max(self.highest_level, after_level)
            self.level_start_step = step
            self.level_start_lives_lost = self.lives_lost_total
            self.level_start_deaths = len(self.death_events)

    def record(self) -> dict[str, Any]:
        return {
            "sticky_overrides": self.sticky_overrides,
            "played_repeats": self.played_repeats,
            "turn_requests": self.turn_requests,
            "sticky_turn_overrides": self.sticky_turn_overrides,
            "missed_turn_candidates": self.missed_turn_candidates,
            "death_count": len(self.death_events),
            "death_events": self.death_events,
            "lives_lost_events": self.lives_lost_events,
            "level_clear_events": self.level_clear_events,
        }


def _raw_state(env: Any) -> dict[str, Any]:
    sim = getattr(env, "_sim", None)
    if sim is None:
        sim = getattr(getattr(env, "unwrapped", env), "_sim", None)
    if sim is None:
        return {}
    state = sim.state()
    return state if isinstance(state, dict) else {}


def _last_action(env: Any) -> int:
    value = getattr(env, "_last_action", None)
    if value is None:
        value = getattr(getattr(env, "unwrapped", env), "_last_action", 0)
    return int(value)


def run_episode(
    adapter: PolicyAdapter,
    meta: dict[str, Any],
    *,
    board: str | Path | dict[str, Any],
    level: int,
    seed: int,
    mode: str = "greedy",
    sticky: float = 0.25,
    delay: int = 30,
    max_steps: int = 30000,
    frame_skip: int | None = None,
    obs_mode: str | None = None,
    random_directions: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    if mode not in ("greedy", "sampled"):
        raise ValueError(f"unknown mode {mode!r}; expected greedy or sampled")
    config = env_config_from_meta(meta, frame_skip)
    if obs_mode is not None:
        config["obs_mode"] = obs_mode
    from killscreen.sim_env import SimPacmanEnv

    env = SimPacmanEnv(
        board,
        level=int(level),
        sticky_action_prob=sticky,
        start_delay_max_frames=delay,
        frame_skip=config["frame_skip"],
        obs_mode=config["obs_mode"],
        random_directions=random_directions,
    )
    rng = np.random.default_rng(seed)
    began = time.perf_counter()
    try:
        obs, info = env.reset(seed=seed)
        adapter.reset(seed)
        adapter.observe_info(info)
        start_level = displayed_level(info)
        start_lives = int(info.get("lives", 3))
        tracker = EpisodeTracker(start_level)
        prev_dots = int(info.get("dots_eaten") or 0)
        prev_ghosts = int(info.get("ghosts_eaten") or 0)
        dots_total = 0
        ghosts_total = 0
        steps = 0
        cleared = False
        terminated = False
        truncated = False
        final_state = env.last_state
        while steps < max_steps:
            adapter.observe_info(info)
            before_state = env.last_state
            previous_played = _last_action(env)
            requested = int(adapter.act(obs, greedy=(mode == "greedy"), rng=rng))
            obs, _reward, terminated, truncated, info = env.step(requested)
            steps += 1
            played = _last_action(env)
            after_state = env.last_state
            final_state = after_state
            tracker.on_step(
                steps,
                requested_action=requested,
                played_action=played,
                previous_played_action=previous_played,
                before_state=before_state,
                after_state=after_state,
                raw_state=_raw_state(env),
                info=info,
            )
            dots = int(info.get("dots_eaten") or 0)
            dots_total += dots - prev_dots if dots >= prev_dots else dots
            prev_dots = dots
            ghosts = int(info.get("ghosts_eaten") or 0)
            ghosts_total += ghosts - prev_ghosts if ghosts >= prev_ghosts else ghosts
            prev_ghosts = ghosts
            if displayed_level(info) > int(level):
                cleared = True
                break
            if terminated or truncated:
                break
        hit_max_steps = steps >= max_steps and not terminated and not truncated and not cleared
        truncated = bool(truncated or hit_max_steps)
        seconds = time.perf_counter() - began
        lives = int(final_state.get("lives", info.get("lives", start_lives)))
        lives_lost = tracker.lives_lost_total
        record = {
            "seed": int(seed),
            "level": int(level),
            "cleared": int(cleared),
            "zero_death_clear": bool(cleared and lives_lost == 0),
            "lives_start": start_lives,
            "lives": lives,
            "lives_lost": lives_lost,
            "steps": steps,
            "score": int(final_state.get("score", info.get("score") or 0)),
            "dots_eaten": int(dots_total),
            "dots_remaining": int(final_state.get("dots_remaining", 0)),
            "ghosts_eaten": int(ghosts_total),
            "highest_level": tracker.highest_level,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "seconds": round(seconds, 3),
            "seconds_per_step": round(seconds / max(1, steps), 5),
        }
        record.update(tracker.record())
        return record
    finally:
        env.close()


def run_chain_episode(
    adapter: PolicyAdapter,
    meta: dict[str, Any],
    *,
    board: str | Path | dict[str, Any],
    start_level: int = 1,
    stop_level: int | None = None,
    seed: int,
    mode: str = "greedy",
    sticky: float = 0.25,
    delay: int = 30,
    max_steps: int = 30000,
    frame_skip: int | None = None,
    obs_mode: str | None = None,
    random_directions: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    if mode not in ("greedy", "sampled"):
        raise ValueError(f"unknown mode {mode!r}; expected greedy or sampled")
    config = env_config_from_meta(meta, frame_skip)
    if obs_mode is not None:
        config["obs_mode"] = obs_mode
    from killscreen.sim_chain_env import SimChainEnv
    from killscreen.sim_env import SimPacmanEnv

    inner = SimPacmanEnv(
        board,
        level=int(start_level),
        sticky_action_prob=sticky,
        start_delay_max_frames=delay,
        frame_skip=config["frame_skip"],
        obs_mode=config["obs_mode"],
        random_directions=random_directions,
        end_on_level_clear=False,
    )
    env = SimChainEnv(inner, stop_at_level=stop_level)
    rng = np.random.default_rng(seed)
    began = time.perf_counter()
    try:
        obs, info = env.reset(seed=seed)
        adapter.reset(seed)
        adapter.observe_info(info)
        start_display = displayed_level(info)
        start_lives = int(info.get("lives", 3))
        tracker = EpisodeTracker(start_display)
        prev_dots = int(info.get("dots_eaten") or 0)
        prev_ghosts = int(info.get("ghosts_eaten") or 0)
        dots_total = 0
        ghosts_total = 0
        steps = 0
        terminated = False
        truncated = False
        final_state = env.last_state
        while steps < max_steps:
            adapter.observe_info(info)
            before_state = env.last_state
            previous_played = _last_action(env)
            requested = int(adapter.act(obs, greedy=(mode == "greedy"), rng=rng))
            obs, _reward, terminated, truncated, info = env.step(requested)
            steps += 1
            played = _last_action(env)
            after_state = env.last_state
            final_state = after_state
            tracker.on_step(
                steps,
                requested_action=requested,
                played_action=played,
                previous_played_action=previous_played,
                before_state=before_state,
                after_state=after_state,
                raw_state=_raw_state(env),
                info=info,
            )
            dots = int(info.get("dots_eaten") or 0)
            dots_total += dots - prev_dots if dots >= prev_dots else dots
            prev_dots = dots
            ghosts = int(info.get("ghosts_eaten") or 0)
            ghosts_total += ghosts - prev_ghosts if ghosts >= prev_ghosts else ghosts
            prev_ghosts = ghosts
            if terminated or truncated:
                break
        hit_max_steps = steps >= max_steps and not terminated and not truncated
        truncated = bool(truncated or hit_max_steps)
        seconds = time.perf_counter() - began
        lives = int(final_state.get("lives", info.get("lives", start_lives)))
        highest_level = int(tracker.highest_level)
        levels_cleared = int(info.get("levels_cleared", max(0, highest_level - start_display)))
        lives_lost = int(info.get("lives_lost", tracker.lives_lost_total))
        reached_stop = bool(stop_level is not None and highest_level >= int(stop_level))
        record = {
            "seed": int(seed),
            "start_level": int(start_level),
            "stop_level": None if stop_level is None else int(stop_level),
            "highest_level": highest_level,
            "levels_cleared": levels_cleared,
            "reached_stop": reached_stop,
            "lives_start": start_lives,
            "lives": lives,
            "lives_lost": lives_lost,
            "steps": steps,
            "score": int(final_state.get("score", info.get("score") or 0)),
            "dots_eaten": int(dots_total),
            "dots_remaining": int(final_state.get("dots_remaining", 0)),
            "ghosts_eaten": int(ghosts_total),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "seconds": round(seconds, 3),
            "seconds_per_step": round(seconds / max(1, steps), 5),
        }
        record.update(tracker.record())
        return record
    finally:
        env.close()


def summarize_chain_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    games = len(rows)
    if not games:
        return {
            "games": 0,
            "mean_highest_level": 0.0,
            "median_highest_level": 0.0,
            "max_highest_level": 0,
            "min_highest_level": 0,
            "mean_levels_cleared": 0.0,
            "total_levels_cleared": 0,
            "reached_stop": 0,
            "total_lives_lost": 0,
            "mean_lives_lost": 0.0,
            "mean_score": 0.0,
            "mean_steps": 0.0,
            "median_steps": 0.0,
            "mean_dots_eaten": 0.0,
            "mean_ghosts_eaten": 0.0,
            "mean_seconds": 0.0,
            "total_seconds": 0.0,
            "deaths": 0,
            "sticky_overrides": 0,
            "mean_sticky_overrides": 0.0,
            "sticky_override_rate": 0.0,
            "missed_turn_candidates": 0,
            "mean_missed_turn_candidates": 0.0,
        }
    highest = [int(row.get("highest_level", 0)) for row in rows]
    total_steps = sum(int(row.get("steps", 0)) for row in rows)
    total_sticky = sum(int(row.get("sticky_overrides", 0)) for row in rows)
    total_missed = sum(int(row.get("missed_turn_candidates", 0)) for row in rows)

    def mean(key: str) -> float:
        return float(np.mean([row.get(key, 0) for row in rows]))

    return {
        "games": games,
        "mean_highest_level": float(np.mean(highest)),
        "median_highest_level": float(np.median(highest)),
        "max_highest_level": int(max(highest)),
        "min_highest_level": int(min(highest)),
        "mean_levels_cleared": mean("levels_cleared"),
        "total_levels_cleared": int(sum(int(row.get("levels_cleared", 0)) for row in rows)),
        "reached_stop": int(sum(1 for row in rows if row.get("reached_stop"))),
        "total_lives_lost": int(sum(int(row.get("lives_lost", 0)) for row in rows)),
        "mean_lives_lost": mean("lives_lost"),
        "mean_score": mean("score"),
        "mean_steps": mean("steps"),
        "median_steps": float(np.median([row.get("steps", 0) for row in rows])),
        "mean_dots_eaten": mean("dots_eaten"),
        "mean_ghosts_eaten": mean("ghosts_eaten"),
        "mean_seconds": mean("seconds"),
        "total_seconds": float(sum(row.get("seconds", 0.0) for row in rows)),
        "deaths": int(sum(len(row.get("death_events", [])) for row in rows)),
        "sticky_overrides": total_sticky,
        "mean_sticky_overrides": total_sticky / games,
        "sticky_override_rate": total_sticky / max(1, total_steps),
        "missed_turn_candidates": total_missed,
        "mean_missed_turn_candidates": total_missed / games,
    }


def summarize_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    games = len(rows)
    if not games:
        return {
            "games": 0,
            "cleared": 0,
            "clear_rate": 0.0,
            "zero_death_clears": 0,
            "total_lives_lost": 0,
            "mean_lives_lost": 0.0,
            "mean_steps": 0.0,
            "median_steps": 0.0,
            "mean_score": 0.0,
            "mean_dots_eaten": 0.0,
            "mean_ghosts_eaten": 0.0,
            "mean_seconds": 0.0,
            "total_seconds": 0.0,
            "deaths": 0,
            "sticky_overrides": 0,
            "mean_sticky_overrides": 0.0,
            "sticky_override_rate": 0.0,
            "missed_turn_candidates": 0,
            "mean_missed_turn_candidates": 0.0,
        }
    cleared = sum(int(row["cleared"]) for row in rows)
    total_steps = sum(int(row["steps"]) for row in rows)
    total_sticky = sum(int(row.get("sticky_overrides", 0)) for row in rows)
    total_missed = sum(int(row.get("missed_turn_candidates", 0)) for row in rows)

    def mean(key: str) -> float:
        return float(np.mean([row.get(key, 0) for row in rows]))

    return {
        "games": games,
        "cleared": cleared,
        "clear_rate": cleared / games,
        "zero_death_clears": sum(1 for row in rows if row.get("zero_death_clear")),
        "total_lives_lost": int(sum(row.get("lives_lost", 0) for row in rows)),
        "mean_lives_lost": mean("lives_lost"),
        "mean_steps": mean("steps"),
        "median_steps": float(np.median([row.get("steps", 0) for row in rows])),
        "mean_score": mean("score"),
        "mean_dots_eaten": mean("dots_eaten"),
        "mean_ghosts_eaten": mean("ghosts_eaten"),
        "mean_seconds": mean("seconds"),
        "total_seconds": float(sum(row.get("seconds", 0.0) for row in rows)),
        "deaths": int(sum(len(row.get("death_events", [])) for row in rows)),
        "sticky_overrides": total_sticky,
        "mean_sticky_overrides": total_sticky / games,
        "sticky_override_rate": total_sticky / max(1, total_steps),
        "missed_turn_candidates": total_missed,
        "mean_missed_turn_candidates": total_missed / games,
    }


_ADAPTER_CACHE: dict[tuple[str, str], tuple[PolicyAdapter, dict[str, Any]]] = {}


def _cached_adapter(policy: str, device: str = "cpu") -> tuple[PolicyAdapter, dict[str, Any]]:
    key = (str(policy), device)
    if key not in _ADAPTER_CACHE:
        _ADAPTER_CACHE[key] = load_policy_adapter(policy, device)
    return _ADAPTER_CACHE[key]


def _evaluate_task(job: dict[str, Any]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    adapter, meta = _cached_adapter(job["policy"])
    if job.get("chain"):
        return run_chain_episode(
            adapter,
            meta,
            board=job["board"],
            start_level=job["start_level"],
            stop_level=job["stop_level"],
            seed=job["seed"],
            mode=job["mode"],
            sticky=job["sticky"],
            delay=job["delay"],
            max_steps=job["max_steps"],
            frame_skip=job["frame_skip"],
            obs_mode=job.get("obs_mode"),
            random_directions=job["random_directions"],
        )
    return run_episode(
        adapter,
        meta,
        board=job["board"],
        level=job["level"],
        seed=job["seed"],
        mode=job["mode"],
        sticky=job["sticky"],
        delay=job["delay"],
        max_steps=job["max_steps"],
        frame_skip=job["frame_skip"],
        obs_mode=job.get("obs_mode"),
        random_directions=job["random_directions"],
    )


def evaluate_chain(
    policy: str | Path,
    board: str | Path | dict[str, Any],
    seeds: list[int] | None = None,
    *,
    start_level: int | None = None,
    stop_level: int | None = None,
    mode: str = "greedy",
    sticky: float = 0.25,
    delay: int = 30,
    max_steps: int = 30000,
    workers: int = 1,
    random_directions: np.ndarray | list[int] | None = None,
    frame_skip: int | None = None,
    obs_mode: str | None = None,
) -> dict[str, Any]:
    adapter, meta = load_policy_adapter(policy)
    config = env_config_from_meta(meta, frame_skip)
    if obs_mode is not None:
        config["obs_mode"] = obs_mode
    if start_level is None:
        start_level = int(meta.get("chain_start_level") or meta.get("start_level") or 1)
    start_level = int(start_level)
    if not 1 <= start_level <= 256:
        raise ValueError("start_level must be in 1..256")
    if stop_level is None:
        meta_stop = meta.get("chain_stop_level")
        stop_level = None if meta_stop is None else int(meta_stop)
    else:
        stop_level = int(stop_level)
    if stop_level is not None and stop_level <= start_level:
        raise ValueError("stop_level must be greater than start_level")
    seeds = list(seeds or [])
    if not seeds:
        raise ValueError("at least one seed is required")
    jobs = [
        {
            "policy": str(policy),
            "chain": True,
            "board": board,
            "start_level": start_level,
            "stop_level": stop_level,
            "seed": int(seed),
            "mode": mode,
            "sticky": float(sticky),
            "delay": int(delay),
            "max_steps": int(max_steps),
            "frame_skip": config["frame_skip"],
            "obs_mode": obs_mode,
            "random_directions": random_directions,
        }
        for seed in seeds
    ]
    began = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for job in jobs:
            rows.append(
                run_chain_episode(
                    adapter,
                    meta,
                    board=job["board"],
                    start_level=job["start_level"],
                    stop_level=job["stop_level"],
                    seed=job["seed"],
                    mode=job["mode"],
                    sticky=job["sticky"],
                    delay=job["delay"],
                    max_steps=job["max_steps"],
                    frame_skip=job["frame_skip"],
                    obs_mode=job["obs_mode"],
                    random_directions=job["random_directions"],
                )
            )
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(_evaluate_task, jobs))
    return {
        "policy": str(policy),
        "policy_meta": meta,
        "chain": True,
        "mode": mode,
        "board": board if isinstance(board, dict) else str(board),
        "sticky": float(sticky),
        "start_delay_max_frames": int(delay),
        "frame_skip": config["frame_skip"],
        "max_steps": int(max_steps),
        "seeds": seeds,
        "start_level": start_level,
        "stop_level": stop_level,
        "summary": summarize_chain_episodes(rows),
        "episodes": rows,
        "seconds": round(time.perf_counter() - began, 3),
        "workers": int(workers),
    }


def evaluate(
    policy: str | Path,
    board: str | Path | dict[str, Any],
    levels: list[int] | None = None,
    seeds: list[int] | None = None,
    *,
    mode: str = "greedy",
    sticky: float = 0.25,
    delay: int = 30,
    max_steps: int = 30000,
    workers: int = 1,
    random_directions: np.ndarray | list[int] | None = None,
    frame_skip: int | None = None,
    obs_mode: str | None = None,
    chain: bool = False,
    chain_start_level: int | None = None,
    chain_stop_level: int | None = None,
) -> dict[str, Any]:
    if chain:
        return evaluate_chain(
            policy,
            board,
            seeds,
            start_level=chain_start_level,
            stop_level=chain_stop_level,
            mode=mode,
            sticky=sticky,
            delay=delay,
            max_steps=max_steps,
            workers=workers,
            random_directions=random_directions,
            frame_skip=frame_skip,
            obs_mode=obs_mode,
        )
    adapter, meta = load_policy_adapter(policy)
    config = env_config_from_meta(meta, frame_skip)
    if obs_mode is not None:
        config["obs_mode"] = obs_mode
    if levels is None:
        levels = [int(meta.get("start_level") or 21)]
    levels = [int(level) for level in levels]
    seeds = list(seeds or [])
    if not seeds:
        raise ValueError("at least one seed is required")
    jobs = [
        {
            "policy": str(policy),
            "board": board,
            "level": level,
            "seed": int(seed),
            "mode": mode,
            "sticky": float(sticky),
            "delay": int(delay),
            "max_steps": int(max_steps),
            "frame_skip": config["frame_skip"],
            "obs_mode": obs_mode,
            "random_directions": random_directions,
        }
        for level in levels
        for seed in seeds
    ]
    began = time.perf_counter()
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for job in jobs:
            rows.append(
                run_episode(
                    adapter,
                    meta,
                    board=job["board"],
                    level=job["level"],
                    seed=job["seed"],
                    mode=job["mode"],
                    sticky=job["sticky"],
                    delay=job["delay"],
                    max_steps=job["max_steps"],
                    frame_skip=job["frame_skip"],
                    obs_mode=job["obs_mode"],
                    random_directions=job["random_directions"],
                )
            )
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            rows = list(pool.map(_evaluate_task, jobs))
    by_level = {
        str(level): summarize_episodes([row for row in rows if row["level"] == level])
        for level in levels
    }
    return {
        "policy": str(policy),
        "policy_meta": meta,
        "mode": mode,
        "board": board if isinstance(board, dict) else str(board),
        "sticky": float(sticky),
        "start_delay_max_frames": int(delay),
        "frame_skip": config["frame_skip"],
        "max_steps": int(max_steps),
        "seeds": seeds,
        "levels": by_level,
        "summary": summarize_episodes(rows),
        "episodes": rows,
        "seconds": round(time.perf_counter() - began, 3),
        "workers": int(workers),
    }
