"""Play real Pac-Man with an LLM (base or LoRA adapter) through KillscreenEnv.

The model sees the text observation from RAM + video RAM and replies with an
action name; the action is executed in lockstep. Reports score and highest
level against the random baseline and the PPO teacher on the same seeds.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/gameplay_eval.py \
      --base-model Qwen/Qwen3-0.6B \
      --adapter data/flywheel/artifacts/pacman/runs/<run>/adapter \
      --seeds 10000-10004 --max-steps 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from killscreen.env import KillscreenEnv
from killscreen.eval import (
    checkpoint_policy,
    evaluate_policy,
    parse_seeds,
    random_policy,
    run_episode,
)
from killscreen.ppo import load_checkpoint
from killscreen.text import parse_action

ROOT = Path(__file__).resolve().parents[1]


def load_llm(base_model: str, adapter: str | None):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def llm_policy(model, tokenizer, actions: list[str], chat_template_kwargs: dict, stats: dict):
    def policy(obs_text: str, info: dict) -> int:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": obs_text}],
            tokenize=False,
            add_generation_prompt=True,
            **chat_template_kwargs,
        )
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **ids,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        reply = tokenizer.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        action = parse_action(reply.strip(), actions)
        stats["steps"] += 1
        if action is None:
            stats["invalid"] += 1
            return 0
        return actions.index(action)

    return policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="pacman")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter", default=None, help="PEFT adapter directory (omit for base)")
    parser.add_argument("--seeds", default="10000-10004")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--teacher", default=str(ROOT / "checkpoints" / "pacman_champion.pt"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--no-baselines", action="store_true")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    chat_template_kwargs = {"enable_thinking": False}
    model, tokenizer = load_llm(args.base_model, args.adapter)
    stats = {"steps": 0, "invalid": 0}
    env = KillscreenEnv(
        args.game,
        obs_mode="text",
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
    )
    episodes = []
    try:
        policy = llm_policy(model, tokenizer, env.game.action_names(), chat_template_kwargs, stats)
        for seed in seeds:
            episodes.append(run_episode(env, policy, seed, max_steps=args.max_steps))
    finally:
        env.close()

    result = {
        "label": args.adapter or args.base_model,
        "episodes": episodes,
        "invalid_actions": stats["invalid"],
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
            teacher_model, meta = load_checkpoint(args.teacher, device="cuda")
            result["ppo_teacher"] = evaluate_policy(
                meta["game"],
                lambda seed: checkpoint_policy(teacher_model, device="cuda"),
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

    print(f"policy: {result['label']}  seeds: {len(seeds)}")
    print(
        f"LLM            score {result['mean_score']:.1f}  "
        f"level {result['mean_highest_level']:.2f}  "
        f"dots {result['mean_dots_eaten']:.1f}  ghosts {result['mean_ghosts_eaten']:.2f}  "
        f"steps {result['mean_steps']:.0f}  invalid actions {stats['invalid']}/{stats['steps']}"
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
