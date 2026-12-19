"""Sampled-policy comparison for Donkey Kong checkpoints (unshaped vs shaped).

Greedy policies on DK can be degenerate; this evaluates the stochastic policy
on 20 held-out seeds and reports score, max height reached alive, and steps.
Per-episode results go to runs/dkong_sample_eval.json.

Usage: KILLSCREEN_ROM_PATH=... uv run python scripts/eval_dk_sample.py
"""

import json
from pathlib import Path

import numpy as np
import torch

from killscreen.env import KillscreenEnv
from killscreen.ppo import _obs_to_tensor, auto_device, load_checkpoint

DEVICE = auto_device()


def run(ckpt, seeds, max_steps=3000):
    model, meta = load_checkpoint(ckpt, device=DEVICE)
    env = KillscreenEnv(
        "dkong",
        obs_mode=meta["obs_mode"],
        frame_skip=meta["frame_skip"],
        stack_frames=meta["stack_frames"],
        obs_size=tuple(meta["obs_size"]),
        downscale=meta["downscale"],
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
    )
    out = []
    for seed in seeds:
        torch.manual_seed(seed)
        obs, info = env.reset(seed=seed)
        score = 0
        min_y = 240
        steps = 0
        lvl = info["level_display"]
        cleared = 0
        prev_lvl = lvl
        while steps < max_steps:
            with torch.no_grad():
                t = _obs_to_tensor(obs, torch.device(DEVICE))
                t = (
                    t.unsqueeze(0)
                    if not isinstance(t, dict)
                    else {k: v.unsqueeze(0) for k, v in t.items()}
                )
                a = int(torch.distributions.Categorical(logits=model.actor(t)).sample().item())
            obs, r, te, tr, info = env.step(a)
            steps += 1
            st = env.last_state
            if st["mario_alive"] == 1:
                min_y = min(min_y, st["mario_y"])
            score = info["score"]
            lvl = info["level_display"]
            cleared += max(0, lvl - prev_lvl)
            prev_lvl = lvl
            if te or tr:
                break
        out.append(
            {
                "seed": seed,
                "score": score,
                "max_height": 240 - min_y,
                "steps": steps,
                "highest_level": lvl,
                "levels_cleared": cleared,
            }
        )
    env.close()
    return out


seeds = list(range(10000, 10020))
results = {}
for label, ckpt in [
    ("unshaped", "checkpoints/dkong_unshaped/step_0798720.pt"),
    ("shaped", "checkpoints/dkong_shaped/step_0798720.pt"),
]:
    eps = results[label] = run(ckpt, seeds)
    print(
        label,
        {
            k: round(float(np.mean([e[k] for e in eps])), 1)
            for k in ("score", "max_height", "steps", "highest_level", "levels_cleared")
        },
        "max score",
        max(e["score"] for e in eps),
        "max height",
        max(e["max_height"] for e in eps),
    )

Path("runs/dkong_sample_eval.json").write_text(json.dumps(results, indent=2))
