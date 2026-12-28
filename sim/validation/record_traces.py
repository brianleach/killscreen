#!/usr/bin/env python3
"""Record MAME traces for simulator validation.

Clean-room note: traces are runtime data from the user's own MAME session. Write
them under gitignored ``data/`` or a temporary directory; never commit them.
Committed code contains only the recording procedure, not any board or trace.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

TRACE_KEYS = [
    "score",
    "lives",
    "level",
    "dots_eaten",
    "dots_remaining",
    "pacman_x",
    "pacman_y",
    "energizer_timer",
    "mode_timer",
    "blinky_sprite",
    "pinky_sprite",
    "inky_sprite",
    "clyde_sprite",
    "pacman_sprite",
    "death_flag",
    "ghosts_eaten",
    "ghost_dot_counter",
    "pinky_counter",
    "inky_counter",
    "clyde_counter",
    "died_in_level",
    "home_timer",
    "elroy1_flag",
    "elroy2_flag",
    "game_state",
    "level_substate",
    "credits",
    "blinky_x",
    "blinky_y",
    "blinky_state",
    "blinky_frightened",
    "pinky_x",
    "pinky_y",
    "pinky_state",
    "pinky_frightened",
    "inky_x",
    "inky_y",
    "inky_state",
    "inky_frightened",
    "clyde_x",
    "clyde_y",
    "clyde_state",
    "clyde_frightened",
]


def _safe_output(path: Path) -> Path:
    resolved = path.resolve()
    repo = Path(__file__).resolve().parents[2]
    allowed = [(repo / "data").resolve(), Path(tempfile.gettempdir()).resolve()]
    for root in allowed:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise SystemExit(f"refusing to write a real trace outside data/ or a temp dir: {path}")


def _row(state: dict[str, int]) -> list[int]:
    return [int(state[key]) for key in TRACE_KEYS]


def _env(level: int, **kwargs: Any):
    from killscreen.env import KillscreenEnv
    from killscreen.pacman_start import start_at

    env = KillscreenEnv("pacman", obs_mode="maze", **kwargs)
    return env, start_at


def record_route(
    level: int,
    route: Path,
    out: Path,
    *,
    seed: int = 0,
    transition: bool = True,
    stop_after_clear: bool = False,
) -> dict[str, Any]:
    """Record a frame-level trace while replaying one per-frame route."""
    from killscreen.pacman_start import start_at

    env, _ = _env(
        level,
        frame_skip=1,
        sticky_action_prob=0,
        start_delay_max_frames=0,
    )
    env.reset(seed=seed)
    if level == 1:
        # The level-1 route starts from the reset frame (one boot frame in), matching
        # scripts/pacman_routes.py replay.
        start_kind = "snapshot"
    else:
        start_at(env, level)
        start_kind = "fresh"
    actions = np.load(route).reshape(-1)
    states = [_row(env.last_state)]
    applied: list[int] = []
    cleared = False
    for action in actions:
        env.step(int(action))
        applied.append(int(action))
        states.append(_row(env.last_state))
        st = env.last_state
        if st["dots_eaten"] == 244 and st["level_substate"] != 3:
            cleared = True
            break
        if st["level"] >= level:
            cleared = True
            break
    if not cleared:
        raise RuntimeError(f"route L{level} did not clear level {level}")
    if transition and not stop_after_clear:
        target_raw = level  # next displayed level is level+1 -> raw level
        for _ in range(2000):
            env.step(0)
            applied.append(0)
            states.append(_row(env.last_state))
            st = env.last_state
            if st["level"] == target_raw and st["level_substate"] == 3 and st["dots_eaten"] == 0:
                break
        else:
            raise RuntimeError(f"level {level + 1} never went live")
    target = _safe_output(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        keys=np.array(TRACE_KEYS),
        states=np.array(states, dtype=np.int64),
        actions=np.array(applied, dtype=np.int64),
        level=np.int64(level),
        start_kind=np.array(start_kind),
    )
    return {
        "out": str(target),
        "level": level,
        "frames": len(states) - 1,
        "cleared": True,
        "transition": bool(transition and not stop_after_clear),
        "start_kind": start_kind,
    }


def record_policy(
    level: int,
    out: Path,
    *,
    seed: int = 0,
    steps: int = 3000,
    sticky: float = 0.25,
    delay: int = 0,
    action_seed: int = 0,
) -> dict[str, Any]:
    """Record a step-level trace with 4-frame held actions and sticky actions."""
    from killscreen.pacman_start import start_at

    env, _ = _env(
        level,
        frame_skip=4,
        sticky_action_prob=sticky,
        start_delay_max_frames=0,
    )
    env.reset(seed=seed)
    start_at(env, level, delay=delay)
    rng = np.random.default_rng(action_seed)
    states = [_row(env.last_state)]
    actions: list[int] = []
    held: list[int] = []
    for _ in range(steps):
        action = int(rng.integers(1, 5))
        actions.append(action)
        env.step(action)
        held.append(int(env._last_action))
        states.append(_row(env.last_state))
        if env.last_state["lives"] == 0:
            break
    target = _safe_output(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        keys=np.array(TRACE_KEYS),
        states=np.array(states, dtype=np.int64),
        actions=np.array(actions, dtype=np.int64),
        held=np.array(held, dtype=np.int64),
        delay=np.int64(delay),
    )
    return {"out": str(target), "level": level, "states": len(states), "delay": delay}


def record_frame_actions(
    level: int,
    actions_path: Path,
    out: Path,
    *,
    seed: int = 0,
    reset_start: bool = False,
) -> dict[str, Any]:
    """Record a frame-level trace for an explicit per-frame action sequence."""
    from killscreen.pacman_start import start_at

    env, _ = _env(
        level,
        frame_skip=1,
        sticky_action_prob=0,
        start_delay_max_frames=0,
    )
    env.reset(seed=seed)
    if reset_start:
        start_kind = "snapshot"
    else:
        start_at(env, level)
        start_kind = "fresh"
    actions = np.load(actions_path).reshape(-1)
    states = [_row(env.last_state)]
    for action in actions:
        env.step(int(action))
        states.append(_row(env.last_state))
    target = _safe_output(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        keys=np.array(TRACE_KEYS),
        states=np.array(states, dtype=np.int64),
        actions=np.array(actions, dtype=np.int64),
        level=np.int64(level),
        start_kind=np.array(start_kind),
    )
    return {
        "out": str(target),
        "level": level,
        "frames": len(states) - 1,
        "start_kind": start_kind,
    }


def record_checkpoint_policy(
    level: int,
    policy_path: Path,
    out: Path,
    *,
    seed: int = 0,
    steps: int = 30000,
    sticky: float = 0.25,
    delay_max_frames: int = 30,
    delay: int | None = None,
) -> dict[str, Any]:
    """Record a MAME trace while a checkpoint plays one level greedily."""
    import torch

    from killscreen.env import KillscreenEnv
    from killscreen.pacman_start import start_at
    from killscreen.ppo import greedy_action, load_checkpoint

    torch.set_num_threads(1)
    model, meta = load_checkpoint(str(policy_path), device="cpu")
    env = KillscreenEnv(
        "pacman",
        obs_mode=meta["obs_mode"],
        frame_skip=meta["frame_skip"],
        until_ready=meta.get("until_ready", False),
        stack_frames=meta.get("stack_frames", 4),
        obs_size=tuple(meta["obs_size"]),
        downscale=meta.get("downscale", "area"),
        sticky_action_prob=sticky,
        start_delay_max_frames=0,
    )
    try:
        env.reset(seed=seed)
        if delay is None:
            delay_value = (
                int(env.np_random.integers(0, delay_max_frames + 1))
                if delay_max_frames > 0
                else 0
            )
        else:
            delay_value = int(delay)
        obs, info = start_at(env, level, delay=delay_value)
        states = [_row(env.last_state)]
        actions: list[int] = []
        held: list[int] = []
        cleared = False
        for _ in range(steps):
            action = int(greedy_action(model, obs, device="cpu"))
            actions.append(action)
            obs, _reward, terminated, truncated, info = env.step(action)
            held.append(int(env._last_action))
            states.append(_row(env.last_state))
            if int(info["level_display"]) > level:
                cleared = True
                break
            if terminated or truncated:
                break
    finally:
        env.close()
    target = _safe_output(out)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        target,
        keys=np.array(TRACE_KEYS),
        states=np.array(states, dtype=np.int64),
        actions=np.array(actions, dtype=np.int64),
        held=np.array(held, dtype=np.int64),
        delay=np.int64(delay_value),
        level=np.int64(level),
        seed=np.int64(seed),
    )
    return {
        "out": str(target),
        "level": level,
        "seed": seed,
        "delay": delay_value,
        "states": len(states),
        "steps": len(actions),
        "cleared": cleared,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    route_cmd = sub.add_parser("route")
    route_cmd.add_argument("--level", type=int, required=True)
    route_cmd.add_argument("--route", type=Path, required=True)
    route_cmd.add_argument("--out", type=Path, required=True)
    route_cmd.add_argument("--no-transition", action="store_true")
    route_cmd.add_argument("--stop-after-clear", action="store_true")
    actions_cmd = sub.add_parser("frame-actions")
    actions_cmd.add_argument("--level", type=int, required=True)
    actions_cmd.add_argument("--actions", type=Path, required=True)
    actions_cmd.add_argument("--out", type=Path, required=True)
    actions_cmd.add_argument("--reset-start", action="store_true")
    policy_cmd = sub.add_parser("policy")
    policy_cmd.add_argument("--level", type=int, required=True)
    policy_cmd.add_argument("--out", type=Path, required=True)
    policy_cmd.add_argument("--seed", type=int, default=0)
    policy_cmd.add_argument("--steps", type=int, default=3000)
    policy_cmd.add_argument("--sticky", type=float, default=0.25)
    policy_cmd.add_argument("--delay", type=int, default=0)
    policy_cmd.add_argument("--action-seed", type=int, default=0)
    ckpt_cmd = sub.add_parser("checkpoint-policy")
    ckpt_cmd.add_argument("--level", type=int, required=True)
    ckpt_cmd.add_argument("--policy", type=Path, required=True)
    ckpt_cmd.add_argument("--out", type=Path, required=True)
    ckpt_cmd.add_argument("--seed", type=int, default=0)
    ckpt_cmd.add_argument("--steps", type=int, default=30000)
    ckpt_cmd.add_argument("--sticky", type=float, default=0.25)
    ckpt_cmd.add_argument("--delay-max-frames", type=int, default=30)
    ckpt_cmd.add_argument("--delay", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "route":
        info = record_route(
            args.level,
            args.route,
            args.out,
            transition=not args.no_transition,
            stop_after_clear=args.stop_after_clear,
        )
    elif args.command == "frame-actions":
        info = record_frame_actions(
            args.level,
            args.actions,
            args.out,
            reset_start=args.reset_start,
        )
    elif args.command == "policy":
        info = record_policy(
            args.level,
            args.out,
            seed=args.seed,
            steps=args.steps,
            sticky=args.sticky,
            delay=args.delay,
            action_seed=args.action_seed,
        )
    else:
        info = record_checkpoint_policy(
            args.level,
            args.policy,
            args.out,
            seed=args.seed,
            steps=args.steps,
            sticky=args.sticky,
            delay_max_frames=args.delay_max_frames,
            delay=args.delay,
        )
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
