"""Learned-policy evaluation in MAME for Pac-Man checkpoints.

Checkpoints are loaded through ``killscreen.sim_eval.load_policy_adapter`` so
both ActorCritic and recurrent PPO checkpoints work, with hidden state reset
once per episode.  Env settings (observation mode, frame skip, stack and
downscale) come from the checkpoint metadata.  Per-seed episode rows keep the
fields ``scripts/compare_sim_mame.py`` reads from MAME evaluations.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from killscreen.eval import PolicyFn, env_settings, play_games
from killscreen.sim_eval import (
    PolicyAdapter,
    block_seeds,
    check_seed_conflicts,
    load_policy_adapter,
    load_seed_manifest,
    parse_seeds,
)


def make_adapter_policy(
    adapter: PolicyAdapter, seed: int, *, mode: str = "greedy"
) -> PolicyFn:
    """Reset the adapter once for this episode and return a step policy."""
    if mode not in ("greedy", "sampled"):
        raise ValueError(f"unknown mode {mode!r}; expected greedy or sampled")
    adapter.reset(seed)
    rng = np.random.default_rng(seed)
    greedy = mode == "greedy"

    def policy(obs: Any, info: dict) -> int:
        adapter.observe_info(info)
        return int(adapter.act(obs, greedy=greedy, rng=rng))

    return policy


def adapter_policy_factory(adapter: PolicyAdapter, *, mode: str = "greedy"):
    """Return a play_games policy factory that resets the adapter per episode."""

    def factory(seed: int) -> PolicyFn:
        return make_adapter_policy(adapter, seed, mode=mode)

    return factory


def mame_env_kwargs(
    meta: dict[str, Any], *, sticky: float = 0.25, delay: int = 30
) -> dict[str, Any]:
    """KillscreenEnv options from checkpoint metadata, with eval sticky/delay."""
    kwargs = env_settings(meta)
    kwargs.pop("start_level", None)
    kwargs["sticky_action_prob"] = float(sticky)
    kwargs["start_delay_max_frames"] = int(delay)
    return kwargs


def resolve_eval_seeds(
    *,
    seeds: str | list[int] | None = None,
    seed_block: str | None = None,
    seed_count: int | None = None,
    seed_manifest: str | Path | None = None,
    confirm_final_test: bool = False,
    allow_spent_seeds: bool = False,
) -> tuple[list[int], str | None]:
    manifest = load_seed_manifest(seed_manifest)
    if seeds is not None:
        resolved = parse_seeds(seeds) if isinstance(seeds, str) else [int(seed) for seed in seeds]
        check_seed_conflicts(
            resolved,
            manifest,
            allow_final=confirm_final_test,
            allow_spent=allow_spent_seeds,
        )
        return resolved, None
    name = seed_block or "diagnostics"
    resolved = block_seeds(
        name,
        manifest,
        count=seed_count,
        allow_final=confirm_final_test,
    )
    check_seed_conflicts(
        resolved,
        manifest,
        allow_final=confirm_final_test,
        allow_spent=allow_spent_seeds,
    )
    return resolved, name


def summarize_mame_episodes(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    games = len(episodes)
    cleared = sum(int(row.get("levels_cleared", 0)) > 0 for row in episodes)
    lives = [int(row.get("lives_lost_total", 0)) for row in episodes]
    steps = [int(row.get("steps", 0)) for row in episodes]
    scores = [int(row.get("score", 0)) for row in episodes]
    return {
        "games": games,
        "cleared": cleared,
        "clear_rate": cleared / max(1, games),
        "mean_lives_lost": sum(lives) / max(1, games),
        "mean_steps": sum(steps) / max(1, games),
        "mean_score": sum(scores) / max(1, games),
        "total_lives_lost": sum(lives),
    }


def _worker(job: tuple) -> list[dict[str, Any]]:
    import torch

    policy, seeds, level, mode, env_kwargs, options = job
    torch.set_num_threads(1)
    adapter, _meta = load_policy_adapter(policy, device="cpu")
    factory = adapter_policy_factory(adapter, mode=mode)
    return play_games(
        "pacman",
        factory,
        seeds,
        start_level=level,
        stop_after_level=level,
        **options,
        **env_kwargs,
    )


def run_level(
    policy: str | Path,
    level: int,
    seeds: list[int],
    *,
    mode: str = "greedy",
    sticky: float = 0.25,
    delay: int = 30,
    max_steps: int = 30_000,
    workers: int = 3,
    device: str = "cpu",
    adapter: PolicyAdapter | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if meta is None:
        adapter, meta = load_policy_adapter(policy, device=device)
    env_kwargs = mame_env_kwargs(meta, sticky=sticky, delay=delay)
    options = {"max_steps": int(max_steps), "record_dir": None}
    seed_list = [int(seed) for seed in seeds]
    if workers <= 1:
        if adapter is None:
            adapter, _ = load_policy_adapter(policy, device=device)
        factory = adapter_policy_factory(adapter, mode=mode)
        episodes = play_games(
            "pacman",
            factory,
            seed_list,
            start_level=int(level),
            stop_after_level=int(level),
            **options,
            **env_kwargs,
        )
    else:
        chunks = [seed_list[i::workers] for i in range(workers)]
        jobs = [
            (str(policy), chunk, int(level), mode, env_kwargs, options)
            for chunk in chunks
            if chunk
        ]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            episodes = [episode for group in pool.map(_worker, jobs) for episode in group]
    episodes.sort(key=lambda row: row["seed"])
    for row in episodes:
        row.setdefault("level", int(level))
    return {
        "policy": str(policy),
        "level": int(level),
        "seeds": seed_list,
        "mode": mode,
        "sticky": float(sticky),
        "start_delay_max_frames": int(delay),
        "obs_mode": env_kwargs["obs_mode"],
        "frame_skip": env_kwargs["frame_skip"],
        "episodes": episodes,
        "summary": summarize_mame_episodes(episodes),
    }
