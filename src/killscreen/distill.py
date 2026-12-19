"""Teacher export for LLM distillation: (text state -> action) rows."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.text import action_prompt

PolicyFn = Callable[[Any, dict], int]


def export_rows(
    game_path: str | Path,
    policy_factory: Callable[[int], PolicyFn],
    seeds: Sequence[int],
    *,
    max_steps: int = 1500,
    max_rows: int | None = None,
    sticky_action_prob: float = 0.25,
    start_delay_max_frames: int = 30,
    downscale: str = "area",
    eval_rows: bool = False,
) -> list[dict[str, Any]]:
    """Play episodes with a teacher policy and record text state -> action rows.

    Each row is {"messages": [...], "meta": {...}}. Training rows end in an
    assistant turn with the teacher's action name (Flywheel treats them as
    labeled). Eval rows (eval_rows=True) hold only the user prompt plus the
    teacher's action in meta for the command scorer.
    """
    game = resolve_game(game_path)
    env = KillscreenEnv(
        game,
        obs_mode="pixels+ram",
        include_vram=True,
        downscale=downscale,
        sticky_action_prob=sticky_action_prob,
        start_delay_max_frames=start_delay_max_frames,
    )
    rows: list[dict[str, Any]] = []
    try:
        for seed in seeds:
            policy = policy_factory(seed)
            obs, info = env.reset(seed=seed)
            for step in range(max_steps):
                action_idx = int(policy(obs, info))
                action_name = game.actions[action_idx].name
                vram = env.last_vram
                assert vram is not None
                prompt = action_prompt(game, env.last_state, vram)
                if eval_rows:
                    # Flywheel moves extra top-level row keys into row["meta"]
                    # when it normalizes a row, so keep metadata at top level.
                    rows.append(
                        {
                            "messages": [{"role": "user", "content": prompt}],
                            "game": game.name,
                            "seed": seed,
                            "step": step,
                            "teacher_action": action_name,
                        }
                    )
                else:
                    rows.append(
                        {
                            "messages": [
                                {"role": "user", "content": prompt},
                                {"role": "assistant", "content": action_name},
                            ],
                            "meta": {"game": game.name, "seed": seed, "step": step},
                        }
                    )
                obs, _, terminated, truncated, info = env.step(action_idx)
                if terminated or truncated:
                    break
    finally:
        env.close()
    if max_rows is not None and len(rows) > max_rows:
        stride = len(rows) / max_rows
        rows = [rows[int(i * stride)] for i in range(max_rows)]
    return rows


def write_rows(path: str | Path, rows: Sequence[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
