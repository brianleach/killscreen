"""Train PPO against the clean-room Pac-Man simulator.

The board JSON is a runtime path (never committed for the real maze). Checkpoints
carry the same metadata as MAME-trained Pac-Man checkpoints, so load_checkpoint
and eval_sim_policy can read them.

Examples:
  python scripts/train_sim_ppo.py --board data/sim/board_l21.json \
      --resume checkpoints/pac21_sticky_best.pt --near-deaths 0.8 \
      --sticky-action-prob 0.15 --life-loss-ends-return \
      --num-envs 4 --total-timesteps 500000 --out-dir runs/sim_ppo

  python scripts/train_sim_ppo.py --board data/sim/board_l21.json \
      --resume checkpoints/pac21_sticky_best.pt --levels 1-20 \
      --sticky-action-prob 0.25 --near-deaths 0.95 --life-loss-ends-return \
      --num-envs 4 --total-timesteps 500000 --out-dir runs/sim_l1_20
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from killscreen.env import SIM_MAZE_VIEWS, resolve_game
from killscreen.ppo import PPOConfig, load_checkpoint, save_checkpoint, train
from killscreen.sim_env import SimPacmanEnv
from killscreen.sim_lives import SimPacmanLives


class MixedLevels(gym.Wrapper):
    """Choose a displayed level for each fresh reset from a weighted list.

    A saved-state reset (near-death practice) keeps the level of that state.
    """

    def __init__(
        self,
        env: gym.Env,
        levels: list[int] | tuple[int, ...],
        weights: list[float] | tuple[float, ...] | None = None,
    ) -> None:
        super().__init__(env)
        self.levels = [int(level) for level in levels]
        if not self.levels:
            raise ValueError("levels must not be empty")
        if weights is None:
            self.prob = None
        else:
            if len(weights) != len(self.levels):
                raise ValueError("level weights must match levels")
            array = np.asarray(weights, dtype=np.float64)
            if np.any(array < 0) or array.sum() <= 0:
                raise ValueError("level weights must be nonnegative with a positive sum")
            self.prob = array / array.sum()
        self._rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if not options or "state" not in options:
            index = int(self._rng.choice(len(self.levels), p=self.prob))
            self.env.unwrapped.level = self.levels[index]
        return self.env.reset(seed=seed, options=options)


def parse_levels(spec: str) -> list[int]:
    levels: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            levels.extend(range(int(first), int(last) + 1))
        else:
            levels.append(int(part))
    return levels


def parse_weights(spec: str | None) -> list[float] | None:
    if spec is None:
        return None
    return [float(part) for part in spec.split(",") if part.strip()]


def load_random_directions(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray(np.load(path)).reshape(-1)


def make_env(
    board: str,
    *,
    level: int = 21,
    levels: list[int] | None = None,
    level_weights: list[float] | None = None,
    sticky_action_prob: float = 0.25,
    start_delay_max_frames: int = 30,
    frame_skip: int = 4,
    obs_mode: str = "maze_turns",
    max_episode_steps: int | None = None,
    practice_prob: float = 0.0,
    near_deaths: float | None = None,
    random_directions: np.ndarray | list[int] | None = None,
) -> gym.Env:
    env: gym.Env = SimPacmanEnv(
        board,
        level=level,
        sticky_action_prob=sticky_action_prob,
        start_delay_max_frames=start_delay_max_frames,
        frame_skip=frame_skip,
        obs_mode=obs_mode,
        max_episode_steps=max_episode_steps,
        practice_prob=practice_prob,
        random_directions=random_directions,
        end_on_level_clear=True,
    )
    if near_deaths is not None:
        env = SimPacmanLives(env, start_prob=near_deaths)
    if levels:
        env = MixedLevels(env, levels, level_weights)
    return env


def env_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "board": args.board,
        "level": args.level,
        "levels": args.level_list,
        "level_weights": args.level_weight_list,
        "sticky_action_prob": args.sticky_action_prob,
        "start_delay_max_frames": args.start_delay_max_frames,
        "frame_skip": args.frame_skip,
        "obs_mode": args.obs_mode,
        "max_episode_steps": args.max_episode_steps,
        "practice_prob": args.practice_prob,
        "near_deaths": args.near_deaths,
        "random_directions": getattr(args, "random_directions_data", None),
    }


def make_vector_env(args: argparse.Namespace) -> gym.vector.AsyncVectorEnv:
    if args.num_envs < 1:
        raise ValueError("num_envs must be >= 1")
    kwargs = env_kwargs(args)
    return gym.vector.AsyncVectorEnv([partial(make_env, **kwargs) for _ in range(args.num_envs)])


def run_meta(args: argparse.Namespace) -> dict[str, Any]:
    game = resolve_game("pacman")
    if args.obs_mode not in SIM_MAZE_VIEWS:
        raise SystemExit(f"sim training supports maze views, not {args.obs_mode!r}")
    return {
        "game": "pacman",
        "obs_mode": args.obs_mode,
        "frame_skip": args.frame_skip,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [SIM_MAZE_VIEWS[args.obs_mode][1](game)],
        "ram_dim": 0,
        "n_actions": len(game.actions),
        "start_level": args.level if not args.level_list else None,
    }


def resume_weights(path: str, meta: dict[str, Any], logit_scale: float) -> dict[str, Any]:
    model, old_meta = load_checkpoint(path, device="cpu")
    for key in (
        "obs_mode",
        "frame_skip",
        "until_ready",
        "stack_frames",
        "obs_size",
        "downscale",
        "obs_shape",
    ):
        if old_meta.get(key) != meta[key]:
            raise SystemExit(
                f"--resume checkpoint has {key}={old_meta.get(key)!r}, args give {meta[key]!r}"
            )
    weights = model.state_dict()
    if logit_scale != 1.0:
        for name in ("actor.1.weight", "actor.1.bias"):
            weights[name] = weights[name] * logit_scale
    return weights


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--board", default="data/sim/board_l21.json")
    out.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime frightened-ghost direction table (.npy); never committed",
    )
    out.add_argument("--level", type=int, default=21)
    out.add_argument(
        "--levels",
        default=None,
        help="comma list or range of displayed levels to mix across fresh episodes",
    )
    out.add_argument(
        "--level-weights",
        default=None,
        help="optional comma weights matching --levels (default uniform)",
    )
    out.add_argument("--obs-mode", default="maze_turns")
    out.add_argument("--sticky-action-prob", type=float, default=0.25)
    out.add_argument("--start-delay-max-frames", type=int, default=30)
    out.add_argument("--frame-skip", type=int, default=4)
    out.add_argument("--max-episode-steps", type=int, default=None)
    out.add_argument("--practice-prob", type=float, default=0.0)
    out.add_argument(
        "--near-deaths",
        type=float,
        metavar="SHARE",
        default=None,
        help="pay for dots, clears and lost lives alone and start SHARE of episodes near deaths",
    )
    out.add_argument("--num-envs", type=int, default=8)
    out.add_argument("--total-timesteps", type=int, default=500_000)
    out.add_argument("--seed", type=int, default=1)
    out.add_argument("--learning-rate", type=float, default=5e-5)
    out.add_argument("--num-steps", type=int, default=512)
    out.add_argument("--update-epochs", type=int, default=4)
    out.add_argument("--num-minibatches", type=int, default=8)
    out.add_argument("--gamma", type=float, default=0.997)
    out.add_argument("--gae-lambda", type=float, default=0.95)
    out.add_argument("--clip-coef", type=float, default=0.1)
    out.add_argument("--ent-coef", type=float, default=0.001)
    out.add_argument("--vf-coef", type=float, default=0.5)
    out.add_argument("--max-grad-norm", type=float, default=0.5)
    out.add_argument("--no-anneal-lr", action="store_true")
    out.add_argument("--critic-warmup", type=int, default=20)
    out.add_argument("--device", default="auto")
    out.add_argument("--life-loss-ends-return", action="store_true")
    out.add_argument("--resume", default=None)
    out.add_argument("--resume-logit-scale", type=float, default=1.0)
    out.add_argument("--checkpoint-every", type=int, default=50_000)
    out.add_argument("--out-dir", required=True)
    out.add_argument("--log-every", type=int, default=50_000)
    out.add_argument("--torch-threads", type=int, default=1)
    return out


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    args.level_list = parse_levels(args.levels) if args.levels else None
    args.level_weight_list = parse_weights(args.level_weights)
    if args.level_weight_list is not None:
        if not args.level_list:
            parser().error("--level-weights needs --levels")
        if len(args.level_weight_list) != len(args.level_list):
            parser().error("--level-weights must have one value per level")
    args.random_directions_data = load_random_directions(args.random_directions)
    import torch

    torch.set_num_threads(args.torch_threads)
    meta = run_meta(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.jsonl"
    log_file = log_path.open("a")

    def log_fn(record: dict[str, Any]) -> None:
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    config = PPOConfig(
        total_timesteps=args.total_timesteps,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_coef=args.clip_coef,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        anneal_lr=not args.no_anneal_lr,
        life_loss_ends_return=args.life_loss_ends_return,
        critic_warmup=args.critic_warmup,
        seed=args.seed,
        device=args.device,
    )
    init_state_dict = None
    if args.resume:
        init_state_dict = resume_weights(args.resume, meta, args.resume_logit_scale)

    saved_steps: list[int] = []
    last_update = [0]
    last_print = [0]

    def on_update(step: int, stats: dict[str, Any]) -> None:
        last_update[0] = step
        if step - last_print[0] >= args.log_every or step >= args.total_timesteps:
            last_print[0] = step
            print(
                f"step {step:>9d} sps {stats['sps']:>6d} "
                f"return {stats['mean_return']:8.1f} score {stats['mean_score']:7.1f} "
                f"level {stats['mean_highest_level']:.2f} "
                f"dots {stats['mean_dots_eaten']:5.1f} cleared {stats['mean_levels_cleared']:.2f}",
                flush=True,
            )

    def on_checkpoint(step: int, model: Any, cfg: PPOConfig) -> bool:
        path = out_dir / f"step_{step:07d}.pt"
        save_checkpoint(str(path), model, cfg, meta=meta)
        saved_steps.append(step)
        print(f"saved {path}", flush=True)
        return False

    began = time.perf_counter()
    print(
        f"sim ppo board={args.board} envs={args.num_envs} steps={args.total_timesteps} "
        f"levels={args.level_list or args.level} "
        f"sticky={args.sticky_action_prob} near_deaths={args.near_deaths} "
        f"random_directions={args.random_directions} "
        f"life_loss_ends_return={args.life_loss_ends_return}"
        + (f" resume={args.resume}" if args.resume else ""),
        flush=True,
    )
    try:
        model = train(
            lambda: make_vector_env(args),
            config,
            log_fn=log_fn,
            on_update=on_update,
            on_checkpoint=on_checkpoint,
            checkpoint_every=args.checkpoint_every,
            init_state_dict=init_state_dict,
        )
        if not saved_steps or saved_steps[-1] != last_update[0]:
            step = last_update[0]
            path = out_dir / f"step_{step:07d}.pt"
            save_checkpoint(str(path), model, config, meta=meta)
            print(f"saved {path}", flush=True)
    finally:
        log_file.close()
    print(f"done in {time.perf_counter() - began:.1f}s", flush=True)


if __name__ == "__main__":
    main()
