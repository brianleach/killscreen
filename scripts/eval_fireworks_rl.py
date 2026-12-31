"""Evaluate a saved Pac-Man RL sampler snapshot on the fast simulator.

Uses the same text observation, action parser and episode loop as training.
Point ``--model-path`` at the ``final_sampler_snapshot`` in the run's
``result.json``.  Sampling uses the serverless sampler client and may be billed
outside a free training session; check the run's tier and cost rules first.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from killscreen.fireworks_rl import (
    CookbookRendererAdapter,
    EpisodeConfig,
    load_api_key,
    play_episode,
)

DEFAULT_BOARD = "data/sim/board_l21.json"


def load_random_directions(path: str | Path | None) -> Any:
    if path is None:
        return None
    import numpy as np

    return np.asarray(np.load(path)).reshape(-1)


def totals(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Means over the games that were played out; a game the sampler broke off only counts as
    failed."""
    played = [s for s in summaries if "error" not in s]

    def mean(key: str) -> float:
        return sum(s[key] for s in played) / len(played) if played else 0.0

    return {
        "games": len(played),
        "failed_games": len(summaries) - len(played),
        "mean_reward": mean("reward"),
        "mean_score": mean("score"),
        "mean_steps": mean("steps"),
        "mean_parse_failures": mean("parse_failures"),
        "level_display_reached": max((s["level_display"] for s in played), default=0),
        "seeds": [s["seed"] for s in summaries],
    }


async def evaluate(args: argparse.Namespace, config: EpisodeConfig) -> dict[str, Any]:
    from fireworks.training.sdk import FiretitanServiceClient
    from training.utils import build_renderer
    from training.utils.serverless import serverless_base_url
    from training.utils.tokenizers import load_tokenizer

    load_api_key(args.env_file)
    base_url = os.environ.get("FIREWORKS_BASE_URL", "https://api.fireworks.ai")
    service = FiretitanServiceClient(
        api_key=os.environ["FIREWORKS_API_KEY"],
        base_url=serverless_base_url(base_url),
    )
    try:
        tokenizer = load_tokenizer(
            args.tokenizer_model,
            args.tokenizer_revision,
            base_model=args.base_model,
        )
        renderer = build_renderer(
            tokenizer,
            args.tokenizer_model,
            args.renderer_name,
            load_image_processor=False,
            base_model=args.base_model,
        )
        adapter = CookbookRendererAdapter(renderer, tokenizer)
        sampling_client = service.create_sampling_client(
            model_path=args.model_path,
            tokenizer=tokenizer,
        )
        stop_ids = adapter.stop_ids()
        sample_kwargs: dict[str, Any] = {
            "n": 1,
            "max_tokens": args.max_completion_tokens,
            "temperature": args.temperature,
            "top_p": 1.0,
            "top_k": 0,
            "max_seq_len": args.max_seq_len,
            "logprobs": True,
        }
        if stop_ids:
            sample_kwargs["stop"] = stop_ids

        async def sample_fn(prompt_ids: list[int], **kwargs: Any) -> Any:
            completions = await sampling_client.deployment_sampler.sample_with_prompt_tokens(
                prompt_ids, **kwargs
            )
            return completions[0] if completions else None

        rows = []
        summaries = []
        for index in range(args.num_games):
            seed = args.seed_base + index
            row = {"id": f"eval-{seed}", "seed": seed, "level": args.level}
            result = await play_episode(
                adapter=adapter,
                sample_fn=sample_fn,
                sample_kwargs=sample_kwargs,
                row=row,
                config=config,
            )
            rows.append(result)
            summary = result.summary()
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
        if args.out_jsonl:
            out = Path(args.out_jsonl)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(
                "\n".join(json.dumps(summary) for summary in summaries) + "\n"
            )
        aggregate = totals(summaries) | {"model_path": args.model_path}
        print(json.dumps(aggregate, indent=2), flush=True)
        return aggregate
    finally:
        service.close()


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--model-path", required=True, help="final_sampler_snapshot from result.json")
    out.add_argument("--board", default=DEFAULT_BOARD)
    out.add_argument("--random-directions", type=Path, default=None)
    out.add_argument("--base-model", default="accounts/fireworks/models/inkling-2-small")
    out.add_argument("--tokenizer-model", default="thinkingmachines/Inkling-2-Small")
    out.add_argument("--tokenizer-revision", default=None)
    out.add_argument("--renderer-name", default="inkling2_disable_thinking")
    out.add_argument("--level", type=int, default=21)
    out.add_argument("--sticky-action-prob", type=float, default=0.25)
    out.add_argument("--start-delay-max-frames", type=int, default=30)
    out.add_argument("--frame-skip", type=int, default=4)
    out.add_argument("--max-episode-steps", type=int, default=32)
    out.add_argument("--max-completion-tokens", type=int, default=64)
    out.add_argument("--max-seq-len", type=int, default=16384)
    out.add_argument("--temperature", type=float, default=0.0)
    out.add_argument("--num-games", type=int, default=4)
    out.add_argument("--seed-base", type=int, default=920000)
    out.add_argument("--out-jsonl", default=None)
    out.add_argument("--env-file", help="file with FIREWORKS_API_KEY, if it is not set")
    return out


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parser().parse_args(argv)
    config = EpisodeConfig(
        board=args.board,
        level=args.level,
        sticky_action_prob=args.sticky_action_prob,
        start_delay_max_frames=args.start_delay_max_frames,
        frame_skip=args.frame_skip,
        max_episode_steps=args.max_episode_steps,
        end_on_level_clear=True,
        random_directions=load_random_directions(args.random_directions),
        max_prompt_tokens=args.max_seq_len - args.max_completion_tokens,
    )
    return asyncio.run(evaluate(args, config))


if __name__ == "__main__":
    main()
