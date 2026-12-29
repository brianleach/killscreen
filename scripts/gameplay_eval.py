"""Play real Pac-Man with an LLM through KillscreenEnv text mode.

The model sees the text observation from RAM + video RAM and replies with an
action name; the action is executed in lockstep. Reports score and highest
level against the random baseline and the PPO teacher on the same seeds.

Usage (local Hugging Face model plus PEFT adapter):
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/gameplay_eval.py \
      --backend local \
      --base-model Qwen/Qwen3-0.6B \
      --adapter data/flywheel/artifacts/pacman/runs/<run>/adapter \
      --seeds 10000-10004 --max-steps 2000

Usage (Fireworks OpenAI-compatible endpoint, key from FIREWORKS_API_KEY):
  KILLSCREEN_ROM_PATH=/path/to/roms FIREWORKS_API_KEY=... \
      uv run python scripts/gameplay_eval.py \
      --backend fireworks \
      --model accounts/fireworks/models/<model> \
      --seeds 10000-10004 --max-steps 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from killscreen.env import KillscreenEnv
from killscreen.eval import (
    checkpoint_policy,
    evaluate_policy,
    parse_seeds,
    random_policy,
    run_episode,
)
from killscreen.llm_policy import LLMPolicy, LocalTransformersBackend, create_backend

ROOT = Path(__file__).resolve().parents[1]


def _chat_template_kwargs(raw: str | None) -> dict | None:
    if raw is None:
        return None
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--chat-template-kwargs is not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise SystemExit("--chat-template-kwargs must be a JSON object")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="pacman")
    parser.add_argument("--backend", choices=("local", "fireworks", "openai"), default="local")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", default=None, help="PEFT adapter directory (local backend)")
    parser.add_argument(
        "--model",
        default=None,
        help="Remote model name (default from FIREWORKS_MODEL or OPENAI_MODEL)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL (default from FIREWORKS_BASE_URL or OPENAI_BASE_URL)",
    )
    parser.add_argument(
        "--api-key-env",
        default=None,
        help=(
            "Environment variable holding the API key (default FIREWORKS_API_KEY or OPENAI_API_KEY)"
        ),
    )
    parser.add_argument(
        "--chat-template-kwargs",
        default=None,
        help='JSON chat template kwargs, default {"enable_thinking": false}',
    )
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--device", default="cuda", help="Device for local model and PPO teacher")
    parser.add_argument("--seeds", default="10000-10004")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--teacher", default=str(ROOT / "checkpoints" / "pacman_champion.pt"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    chat_backend = create_backend(
        args.backend,
        base_model=args.base_model,
        adapter=args.adapter,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        chat_template_kwargs=_chat_template_kwargs(args.chat_template_kwargs),
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        timeout=args.timeout,
        device=args.device,
    )
    if isinstance(chat_backend, LocalTransformersBackend):
        label = chat_backend.adapter or chat_backend.base_model
        endpoint = None
    else:
        label = chat_backend.model
        endpoint = chat_backend.endpoint

    env = KillscreenEnv(
        args.game,
        obs_mode="text",
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
    )
    episodes = []
    try:
        policy = LLMPolicy(chat_backend.reply, env.game.action_names())
        for seed in seeds:
            episodes.append(run_episode(env, policy, seed, max_steps=args.max_steps))
    finally:
        env.close()

    result = {
        "label": label,
        "backend": args.backend,
        "endpoint": endpoint,
        "episodes": episodes,
        "steps": policy.steps,
        "invalid_actions": policy.invalid,
        "invalid_action_rate": policy.invalid / policy.steps if policy.steps else 0.0,
    }
    result["mean_score"] = sum(e["score"] for e in episodes) / len(episodes)
    result["mean_highest_level"] = sum(e["highest_level"] for e in episodes) / len(episodes)
    result["mean_dots_eaten"] = sum(e["dots_eaten"] for e in episodes) / len(episodes)
    result["mean_ghosts_eaten"] = sum(e["ghosts_eaten"] for e in episodes) / len(episodes)
    result["mean_steps"] = sum(e["steps"] for e in episodes) / len(episodes)

    if not args.no_baselines:
        game_def = env.game
        result["random"] = evaluate_policy(
            args.game,
            lambda seed: random_policy(len(game_def.actions), seed=seed),
            seeds,
            obs_mode="text",
            sticky_action_prob=0.0,
            start_delay_max_frames=0,
            max_steps=args.max_steps,
        )
        if Path(args.teacher).exists():
            from killscreen.ppo import load_checkpoint

            teacher_model, meta = load_checkpoint(args.teacher, device=args.device)
            result["ppo_teacher"] = evaluate_policy(
                meta["game"],
                lambda seed: checkpoint_policy(teacher_model, device=args.device),
                seeds,
                obs_mode=meta["obs_mode"],
                frame_skip=meta["frame_skip"],
                stack_frames=meta["stack_frames"],
                obs_size=tuple(meta["obs_size"]),
                downscale=meta["downscale"],
                sticky_action_prob=0.0,
                start_delay_max_frames=0,
                max_steps=args.max_steps,
            )

    print(f"policy: {result['label']}  backend: {args.backend}  seeds: {len(seeds)}")
    print(
        f"LLM            score {result['mean_score']:.1f}  "
        f"level {result['mean_highest_level']:.2f}  "
        f"dots {result['mean_dots_eaten']:.1f}  ghosts {result['mean_ghosts_eaten']:.2f}  "
        f"steps {result['mean_steps']:.0f}  "
        f"invalid actions {policy.invalid}/{policy.steps}"
    )
    for key in ("random", "ppo_teacher"):
        if key in result:
            s = result[key]
            print(
                f"{key:<14} score {s['mean_score']:.1f}  level {s['mean_highest_level']:.2f}  "
                f"dots {s['mean_dots_eaten']:.1f}  ghosts {s['mean_ghosts_eaten']:.2f}  "
                f"steps {s['mean_steps']:.0f}"
            )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
