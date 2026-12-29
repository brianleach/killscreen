"""Free-tier Fireworks serverless RL pilot for Pac-Man with text observations.

The policy reads the compact text maze from the fast simulator and answers with
one legal action name.  Rewards come only from the Pac-Man game definition's
state-based reward; there are no planner labels, route files or scripted
actions.  The rollout records token-in/token-out turns and hands them to the
cookbook serverless RL recipe with ``training_tier="free"``.

Dry run, local and network-free:
  PYTHONPATH=src python scripts/train_fireworks_rl.py --dry-run \
      --board data/sim/board_l21.json

Real free-tier pilot (use the Fireworks venv and cookbook):
  PYTHONPATH=src:/tmp/opencode/fireworks-cookbook \
      /tmp/opencode/fireworks-venv/bin/python -u scripts/train_fireworks_rl.py \
      --board data/sim/board_l21.json \
      --random-directions /path/to/runtime_rng_cand.npy \
      --env-file /home/bleach/code/insert-coin/.env \
      --base-model accounts/fireworks/models/inkling-2-small \
      --tokenizer-model thinkingmachines/Inkling-2-Small \
      --renderer-name inkling2_disable_thinking \
      --training-tier free --run-dir runs/fireworks_pacman_pilot

The runtime board JSON and frightened-turn table stay under data/ or another
runtime path and are never committed.  The training session stays open after
the run so its checkpoints can be promoted or sampled; see
docs/fireworks-pacman-rl.md for promotion, evaluation and cleanup.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from killscreen.fireworks_rl import (
    ByteAdapter,
    CookbookRendererAdapter,
    EpisodeConfig,
    load_api_key,
    make_rollout_fn,
    make_rows,
    play_episode,
    validate_trace_prefixes,
)

DEFAULT_ENV_FILE = "/home/bleach/code/insert-coin/.env"
DEFAULT_BOARD = "data/sim/board_l21.json"


def load_random_directions(path: str | Path | None) -> Any:
    if path is None:
        return None
    import numpy as np

    return np.asarray(np.load(path)).reshape(-1)


def episode_config_from_args(args: argparse.Namespace) -> EpisodeConfig:
    max_prompt_tokens = int(args.max_seq_len) - int(args.max_completion_tokens)
    if max_prompt_tokens < 1:
        raise SystemExit("--max-seq-len must exceed --max-completion-tokens")
    return EpisodeConfig(
        board=args.board,
        level=args.level,
        sticky_action_prob=args.sticky_action_prob,
        start_delay_max_frames=args.start_delay_max_frames,
        frame_skip=args.frame_skip,
        max_episode_steps=args.max_episode_steps,
        end_on_level_clear=args.end_on_level_clear,
        reward_scale=args.reward_scale,
        random_directions=load_random_directions(args.random_directions),
        max_prompt_tokens=max_prompt_tokens,
        system_prompt=args.system_prompt,
    )


def dry_run(args: argparse.Namespace, episode: EpisodeConfig, run_dir: Path) -> dict[str, Any]:
    adapter_kind = "cookbook"
    try:
        from training.utils import build_renderer
        from training.utils.tokenizers import load_tokenizer

        tokenizer = load_tokenizer(
            args.tokenizer_model,
            getattr(args, "tokenizer_revision", None),
            base_model=args.base_model,
        )
        renderer = build_renderer(
            tokenizer,
            args.tokenizer_model,
            args.renderer_name,
            load_image_processor=False,
            base_model=args.base_model,
        )
        adapter: Any = CookbookRendererAdapter(renderer, tokenizer)
    except ImportError as exc:
        adapter_kind = "byte"
        print(
            f"dry run: cookbook unavailable ({type(exc).__name__}); using byte adapter",
            flush=True,
        )
        adapter = ByteAdapter()

    row = make_rows(args.seed_base, 1, level=args.level)[0]
    max_steps = int(args.dry_run_steps or args.max_episode_steps)
    actions = ["noop", "up", "down", "left", "right"]
    call_count = [0]

    async def sample_fn(prompt_ids: list[int], **sample_kwargs: Any) -> Any:
        del sample_kwargs
        action = actions[call_count[0] % len(actions)]
        call_count[0] += 1
        completion = adapter.encode_assistant(action, idx=1 + 2 * call_count[0])
        return SimpleNamespace(
            prompt_len=len(prompt_ids),
            full_tokens=list(prompt_ids) + list(completion),
            sampling_logprobs=[0.0] * len(completion),
            finish_reason="stop",
            logprobs_echoed=False,
        )

    config = EpisodeConfig(**{**episode.__dict__, "max_episode_steps": max_steps})
    result = asyncio.run(
        play_episode(
            adapter=adapter,
            sample_fn=sample_fn,
            sample_kwargs={},
            row=row,
            config=config,
        )
    )
    validate_trace_prefixes(result.traces)
    summary = {
        "dry_run": True,
        "adapter": adapter_kind,
        "renderer": args.renderer_name,
        "board": str(args.board),
        "result": result.summary(),
        "actions": result.actions,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "dry_run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"dry run ok: adapter={adapter_kind} turns={len(result.traces)} "
          f"reward={result.reward:.1f} score={result.score}", flush=True)
    print(json.dumps(result.summary(), indent=2), flush=True)
    return summary


def make_config(args: argparse.Namespace, run_dir: Path) -> Any:
    from training.recipes.experiment import async_rl_loop_serverless
    from training.utils import WandBConfig

    return async_rl_loop_serverless.Config(
        base_model=args.base_model,
        tokenizer_model=args.tokenizer_model,
        tokenizer_revision=args.tokenizer_revision,
        learning_rate=args.learning_rate,
        completions_per_prompt=args.completions_per_prompt,
        prompt_groups_per_step=args.prompt_groups_per_step,
        max_completion_tokens=args.max_completion_tokens,
        max_seq_len=args.max_seq_len,
        temperature=args.temperature,
        epochs=args.epochs,
        shuffle=False,
        max_rows=max(int(args.rows), 1),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        weight_decay=args.weight_decay,
        max_concurrency_rollout_sample=args.max_concurrency_rollout_sample,
        min_group_size=min(2, int(args.completions_per_prompt)),
        sample_timeout=args.sample_timeout,
        snapshot_prefix=args.snapshot_prefix,
        log_path=str(run_dir),
        metrics_file=str(run_dir / "metrics.jsonl"),
        training_tier=args.training_tier,
        wandb=WandBConfig(
            entity=args.wandb_entity,
            project=args.wandb_project,
            run_name=args.wandb_run_name,
        ),
    )


def train(args: argparse.Namespace, episode: EpisodeConfig, run_dir: Path) -> dict[str, Any]:
    load_api_key(args.env_file)
    from training.recipes.experiment import async_rl_loop_serverless
    from training.utils.progress import TerminalProgress, progress_stop
    from training.utils.rl.losses import has_reward_variance

    rows = make_rows(args.seed_base, args.rows, level=args.level)
    config = make_config(args, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rollout_factory = functools.partial(
        make_rollout_fn,
        task=episode,
        renderer_name=args.renderer_name,
    )
    with TerminalProgress(
        accuracy_metric=None,
        run_dir=run_dir,
        title=f"Pac-Man Fireworks RL · {run_dir.name}",
    ) as progress:
        progress(
            "run_started",
            method="rl",
            base_model=config.base_model,
            run_id=run_dir.name,
            training_tier=args.training_tier,
        )
        try:
            result = async_rl_loop_serverless.main(
                config,
                rollout_fn_factory=rollout_factory,
                dynamic_filter_fn=has_reward_variance,
                rows=rows,
                progress_fn=progress,
            )
        except BaseException as exc:
            progress_stop(progress, exc)
            raise
    summary = {
        "base_model": args.base_model,
        "tokenizer_model": args.tokenizer_model,
        "renderer_name": args.renderer_name,
        "training_tier": args.training_tier,
        "board": str(args.board),
        "random_directions": str(args.random_directions) if args.random_directions else None,
        "level": args.level,
        "rows": len(rows),
        "seed_base": args.seed_base,
        "epochs": args.epochs,
        "completions_per_prompt": args.completions_per_prompt,
        "prompt_groups_per_step": args.prompt_groups_per_step,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "learning_rate": args.learning_rate,
        "result": result,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    snapshot = result.get("final_sampler_snapshot")
    session = result.get("training_session")
    if snapshot:
        print(f"final sampler snapshot: {snapshot}", flush=True)
    if session:
        print(
            "training session left open for checkpoint promotion; see "
            "scripts/promote_fireworks_rl.py and docs/fireworks-pacman-rl.md",
            flush=True,
        )
    return result


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--board", default=DEFAULT_BOARD, help="runtime board JSON; never commit")
    out.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime frightened-turn table (.npy); never commit",
    )
    out.add_argument("--level", type=int, default=21)
    out.add_argument("--sticky-action-prob", type=float, default=0.25)
    out.add_argument("--start-delay-max-frames", type=int, default=30)
    out.add_argument("--frame-skip", type=int, default=4)
    out.add_argument("--max-episode-steps", type=int, default=32)
    out.add_argument(
        "--end-on-level-clear",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    out.add_argument("--reward-scale", type=float, default=1.0)
    out.add_argument("--system-prompt", default=None)

    out.add_argument("--base-model", default="accounts/fireworks/models/inkling-2-small")
    out.add_argument("--tokenizer-model", default="thinkingmachines/Inkling-2-Small")
    out.add_argument("--tokenizer-revision", default=None)
    out.add_argument("--renderer-name", default="inkling2_disable_thinking")
    out.add_argument(
        "--training-tier",
        choices=("free", "paid"),
        default="free",
        help="Serverless tier; free covers Inkling 2 Small and GLM 5.3 Flash",
    )
    out.add_argument("--seed-base", type=int, default=910000)
    out.add_argument("--rows", type=int, default=8)
    out.add_argument("--epochs", type=int, default=1)
    out.add_argument("--prompt-groups-per-step", type=int, default=2)
    out.add_argument("--completions-per-prompt", type=int, default=4)
    out.add_argument("--max-completion-tokens", type=int, default=64)
    out.add_argument("--max-seq-len", type=int, default=16384)
    out.add_argument("--temperature", type=float, default=1.0)
    out.add_argument("--learning-rate", type=float, default=1e-5)
    out.add_argument("--lora-rank", type=int, default=16)
    out.add_argument("--lora-alpha", type=int, default=32)
    out.add_argument("--weight-decay", type=float, default=0.0)
    out.add_argument("--sample-timeout", type=float, default=1800.0)
    out.add_argument("--max-concurrency-rollout-sample", type=int, default=8)
    out.add_argument("--snapshot-prefix", default="pacman-rl")
    out.add_argument("--run-dir", default=f"./fireworks_pacman_rl_{int(time.time())}")
    out.add_argument("--env-file", default=DEFAULT_ENV_FILE)
    out.add_argument("--wandb-entity", default=None)
    out.add_argument("--wandb-project", default="pacman-fireworks-rl")
    out.add_argument("--wandb-run-name", default=None)

    out.add_argument("--dry-run", action="store_true", help="local episode smoke, no network")
    out.add_argument("--dry-run-steps", type=int, default=4)
    return out


def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    args = parser().parse_args(argv)
    if args.rows < 1:
        parser().error("--rows must be >= 1")
    if args.completions_per_prompt < 2:
        parser().error("--completions-per-prompt must be >= 2 for GRPO")
    if args.prompt_groups_per_step < 1:
        parser().error("--prompt-groups-per-step must be >= 1")
    if args.max_concurrency_rollout_sample < args.completions_per_prompt:
        parser().error(
            "--max-concurrency-rollout-sample must be at least --completions-per-prompt"
        )
    if args.training_tier != "free":
        print(
            "warning: this runner defaults to the free tier; a paid run needs "
            "explicit approval before launch",
            flush=True,
        )
    run_dir = Path(args.run_dir)
    episode = episode_config_from_args(args)
    if args.dry_run:
        return dry_run(args, episode, run_dir)
    return train(args, episode, run_dir)


if __name__ == "__main__":
    main()
