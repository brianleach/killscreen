"""Train a recurrent PPO policy on Pac-Man level 21 from observations and rewards.

This is the pure-RL path: no planner rollouts, no planner labels, no route
files and no scripted action selection. The board JSON and frightened-turn table
are runtime paths and are never committed. Sticky actions and start delay can
ramp over training through --sticky-start/--sticky-end and
--start-delay-start/--start-delay-end. Use equal start and end values for a
constant setting.

Checkpoints are gated by default on held-out selection seeds, with a report
under reports/<run>_gate_step<N>.md, a JSONL log in the run directory and
promotion to checkpoints/pacman_sim_rl_champion.pt on a gate win. Pass
--no-gate to skip evaluation, for example in smoke tests.

Example smoke run:
  PYTHONPATH=src python scripts/train_sim_rl.py \
      --board data/sim/board_l21.json \
      --random-directions /path/to/runtime_rng_cand.npy \
      --num-envs 2 --num-steps 16 --sequence-length 8 \
      --total-timesteps 32 --no-gate --out-dir /tmp/sim_rl_smoke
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

from killscreen.env import SIM_MAZE_VIEWS, maze_view_extends, resolve_game
from killscreen.ppo_recurrent import (
    RecurrentPPOConfig,
    load_checkpoint,
    save_checkpoint,
    train_recurrent,
    widen_inputs,
)
from killscreen.sim_chain_env import SimChainEnv
from killscreen.sim_env import SimPacmanEnv
from killscreen.sim_gate import DEFAULT_CHAMPION, DEFAULT_REPORT_DIR, run_gate
from killscreen.sim_lives import SimPacmanLives


class CurriculumEnv(gym.Wrapper):
    """Update sticky-action probability and start-delay range with training progress.

    ``warmup`` is the fraction of training over which the settings ramp from
    start to end; after that they hold at the end values. The default 1.0
    ramps over the whole run.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        sticky_start: float,
        sticky_end: float,
        delay_start: int,
        delay_end: int,
        warmup: float = 1.0,
    ) -> None:
        super().__init__(env)
        for name, value in (("sticky_start", sticky_start), ("sticky_end", sticky_end)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if delay_start < 0 or delay_end < 0:
            raise ValueError("start delay values must be nonnegative")
        if warmup <= 0.0:
            raise ValueError("warmup must be positive")
        self.sticky_start = float(sticky_start)
        self.sticky_end = float(sticky_end)
        self.delay_start = int(delay_start)
        self.delay_end = int(delay_end)
        self.warmup = float(warmup)
        self.progress = 0.0
        self.set_progress(0.0)

    def set_progress(self, progress: float) -> dict[str, Any]:
        self.progress = min(1.0, max(0.0, float(progress)))
        ramp = min(1.0, self.progress / self.warmup)
        sticky = self.sticky_start + (self.sticky_end - self.sticky_start) * ramp
        delay = self.delay_start + (self.delay_end - self.delay_start) * ramp
        delay_frames = int(round(delay))
        base = self.env.unwrapped
        base.sticky_action_prob = sticky
        base.start_delay_max_frames = delay_frames
        return {
            "curriculum_progress": self.progress,
            "sticky_action_prob": sticky,
            "start_delay_max_frames": delay_frames,
        }


class RewardShaper(gym.Wrapper):
    """Pass through or replace the environment reward and add a small step cost.

    In "env" mode the underlying reward (score delta, death penalty and clear
    bonus from the game definition, or the SimPacmanLives reward) is kept. In
    "shaped" mode reward comes from state deltas: dots and energizers eaten,
    ghosts eaten, death penalty, level clear bonus and optional score delta
    (which includes fruit and other score changes).
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        mode: str = "env",
        dot_reward: float = 1.0,
        ghost_reward: float = 10.0,
        death_penalty: float = -20.0,
        clear_bonus: float = 50.0,
        score_weight: float = 0.0,
        step_cost: float = -0.01,
    ) -> None:
        super().__init__(env)
        if mode not in ("env", "shaped"):
            raise ValueError("reward mode must be 'env' or 'shaped'")
        self.mode = mode
        self.dot_reward = float(dot_reward)
        self.ghost_reward = float(ghost_reward)
        self.death_penalty = float(death_penalty)
        self.clear_bonus = float(clear_bonus)
        self.score_weight = float(score_weight)
        self.step_cost = float(step_cost)
        self._prev_state: dict[str, int] | None = None
        self._clear_paid = False

    def _state(self) -> dict[str, int] | None:
        state = getattr(self.env.unwrapped, "last_state", None)
        return dict(state) if isinstance(state, dict) else None

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self._prev_state = self._state()
        self._clear_paid = False
        return obs, info

    def _shaped(self, prev: dict[str, int], cur: dict[str, int]) -> float:
        reward = 0.0
        level_delta = max(0, int(cur.get("level", 0)) - int(prev.get("level", 0)))
        if level_delta == 0:
            prev_remaining = max(0, int(prev.get("dots_remaining", 0)))
            cur_remaining = max(0, int(cur.get("dots_remaining", 0)))
            eaten = max(0, prev_remaining - cur_remaining)
            reward += self.dot_reward * eaten
            ghosts_prev = int(prev.get("ghosts_eaten", 0))
            ghosts_cur = int(cur.get("ghosts_eaten", 0))
            ghost_delta = ghosts_cur - ghosts_prev if ghosts_cur >= ghosts_prev else ghosts_cur
            reward += self.ghost_reward * max(0, ghost_delta)
            if prev_remaining > 0 and cur_remaining == 0 and not self._clear_paid:
                # A single-level wrapper ends the episode on the last dot,
                # before the level counter advances.
                reward += self.clear_bonus
                self._clear_paid = True
        else:
            # The chain wrapper waits through clear and intermission, so the next
            # state is the fresh board with all its dots left. Any dots left on
            # the old board were eaten to clear it.
            prev_remaining = max(0, int(prev.get("dots_remaining", 0)))
            cur_remaining = max(0, int(cur.get("dots_remaining", 0)))
            if (
                prev_remaining
                and int(cur.get("dots_eaten", 0)) == 0
                and cur_remaining > prev_remaining
            ):
                reward += self.dot_reward * prev_remaining
            if not self._clear_paid:
                reward += self.clear_bonus * level_delta
            self._clear_paid = False
        if self.score_weight:
            score_prev = int(prev.get("score", 0))
            score_cur = int(cur.get("score", 0))
            delta = score_cur - score_prev if score_cur >= score_prev else score_cur
            reward += self.score_weight * max(0, delta)
        prev_lives = int(prev.get("lives", 0))
        cur_lives = int(cur.get("lives", 0))
        lives_lost = max(0, prev_lives - cur_lives)
        prev_dead = int(prev.get("death_flag", 0)) != 0
        cur_dead = int(cur.get("death_flag", 0)) != 0
        if prev_dead:
            # The penalty was paid when death_flag rose, before lives updated.
            deaths_paid = 0
        elif cur_dead:
            # Terminal deaths end on the collision frame, before the lives
            # counter decrements. Pay the penalty for this death once.
            deaths_paid = max(1, lives_lost)
        else:
            deaths_paid = lives_lost
        reward += self.death_penalty * deaths_paid
        return reward

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.mode == "shaped":
            current = self._state()
            if current is not None and self._prev_state is not None:
                reward = self._shaped(self._prev_state, current)
            else:
                reward = 0.0
            self._prev_state = current
        return obs, float(reward) + self.step_cost, terminated, truncated, info


def make_env(
    board: str,
    *,
    level: int = 21,
    obs_mode: str = "maze_turns",
    frame_skip: int = 4,
    sticky_start: float = 0.0,
    sticky_end: float = 0.25,
    start_delay_start: int = 0,
    start_delay_end: int = 30,
    max_episode_steps: int | None = None,
    practice_prob: float = 0.0,
    near_deaths: float | None = None,
    random_directions: np.ndarray | list[int] | None = None,
    reward_mode: str = "env",
    dot_reward: float = 1.0,
    ghost_reward: float = 10.0,
    death_penalty: float = -20.0,
    clear_bonus: float = 50.0,
    score_weight: float = 0.0,
    step_cost: float = -0.01,
    chain: bool = False,
    chain_stop_level: int | None = None,
    curriculum_warmup: float = 1.0,
) -> gym.Env:
    env: gym.Env = SimPacmanEnv(
        board,
        level=level,
        sticky_action_prob=sticky_start,
        start_delay_max_frames=start_delay_start,
        frame_skip=frame_skip,
        obs_mode=obs_mode,
        max_episode_steps=max_episode_steps,
        practice_prob=practice_prob,
        random_directions=random_directions,
        end_on_level_clear=not chain,
    )
    if chain:
        env = SimChainEnv(
            env,
            start_prob=0.0 if near_deaths is None else near_deaths,
            stop_at_level=chain_stop_level,
        )
    elif near_deaths is not None:
        env = SimPacmanLives(env, start_prob=near_deaths)
    env = RewardShaper(
        env,
        mode=reward_mode,
        dot_reward=dot_reward,
        ghost_reward=ghost_reward,
        death_penalty=death_penalty,
        clear_bonus=clear_bonus,
        score_weight=score_weight,
        step_cost=step_cost,
    )
    return CurriculumEnv(
        env,
        sticky_start=sticky_start,
        sticky_end=sticky_end,
        delay_start=start_delay_start,
        delay_end=start_delay_end,
        warmup=curriculum_warmup,
    )


def chain_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "chain", False))


def resolved_level(args: argparse.Namespace) -> int:
    if chain_enabled(args) and getattr(args, "chain_start_level", None) is not None:
        return int(args.chain_start_level)
    return int(args.level)


def env_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "board": args.board,
        "level": resolved_level(args),
        "obs_mode": args.obs_mode,
        "frame_skip": args.frame_skip,
        "sticky_start": args.sticky_start,
        "sticky_end": args.sticky_end,
        "start_delay_start": args.start_delay_start,
        "start_delay_end": args.start_delay_end,
        "max_episode_steps": args.max_episode_steps,
        "practice_prob": args.practice_prob,
        "near_deaths": args.near_deaths,
        "random_directions": getattr(args, "random_directions_data", None),
        "reward_mode": args.reward_mode,
        "dot_reward": args.dot_reward,
        "ghost_reward": args.ghost_reward,
        "death_penalty": args.death_penalty,
        "clear_bonus": args.clear_bonus,
        "score_weight": args.score_weight,
        "step_cost": args.step_cost,
        "chain": chain_enabled(args),
        "chain_stop_level": args.chain_stop_level if chain_enabled(args) else None,
        "curriculum_warmup": args.curriculum_warmup,
    }


def make_vector_env(args: argparse.Namespace) -> gym.vector.AsyncVectorEnv:
    if args.num_envs < 1:
        raise ValueError("num_envs must be >= 1")
    kwargs = env_kwargs(args)
    return gym.vector.AsyncVectorEnv([partial(make_env, **kwargs) for _ in range(args.num_envs)])


def load_random_directions(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray(np.load(path)).reshape(-1)


def run_meta(args: argparse.Namespace) -> dict[str, Any]:
    game = resolve_game("pacman")
    if args.obs_mode not in SIM_MAZE_VIEWS:
        raise SystemExit(f"sim training supports maze views, not {args.obs_mode!r}")
    start_level = resolved_level(args)
    meta = {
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
        "start_level": start_level,
        "recurrent": True,
        "policy_arch": "recurrent",
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
    }
    if chain_enabled(args):
        meta["chain"] = True
        meta["chain_start_level"] = start_level
        meta["chain_stop_level"] = args.chain_stop_level
    return meta


def _strict_prefix_shape(old_shape: Any, new_shape: Any) -> bool:
    if not (
        isinstance(old_shape, (list, tuple))
        and isinstance(new_shape, (list, tuple))
        and len(old_shape) == 1
        and len(new_shape) == 1
    ):
        return False
    old_dim, new_dim = old_shape[0], new_shape[0]
    return (
        isinstance(old_dim, int)
        and isinstance(new_dim, int)
        and not isinstance(old_dim, bool)
        and not isinstance(new_dim, bool)
        and 0 < old_dim < new_dim
    )


def resume_weights(path: str, meta: dict[str, Any], logit_scale: float) -> dict[str, Any]:
    model, _, old_meta = load_checkpoint(path, device="cpu")
    if not old_meta.get("recurrent", False):
        raise SystemExit("--resume needs a recurrent PPO checkpoint")
    widening = (
        old_meta.get("obs_shape") != meta["obs_shape"]
        and _strict_prefix_shape(old_meta.get("obs_shape"), meta["obs_shape"])
        and maze_view_extends(old_meta.get("obs_mode"), meta["obs_mode"])
    )
    for key in (
        "obs_mode",
        "frame_skip",
        "until_ready",
        "stack_frames",
        "obs_size",
        "downscale",
        "obs_shape",
        "n_actions",
    ):
        if widening and key in ("obs_mode", "obs_shape"):
            continue
        if old_meta.get(key) != meta[key]:
            raise SystemExit(
                f"--resume checkpoint has {key}={old_meta.get(key)!r}, args give {meta[key]!r}"
            )
    for key in ("hidden_size", "num_layers"):
        if int(old_meta.get(key, 0)) != int(meta[key]):
            raise SystemExit(
                f"--resume checkpoint has {key}={old_meta.get(key)!r}, args give {meta[key]!r}"
            )
    weights = model.state_dict()
    if widening:
        weights = widen_inputs(weights, int(meta["obs_shape"][0]))
        print(
            f"widening resume checkpoint from obs_mode={old_meta['obs_mode']} "
            f"obs_shape={old_meta['obs_shape']} to obs_mode={meta['obs_mode']} "
            f"obs_shape={meta['obs_shape']}",
            flush=True,
        )
    if logit_scale != 1.0:
        for name in ("actor.weight", "actor.bias"):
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
        "--chain",
        action="store_true",
        help="train whole-game chain episodes across cleared levels with SimChainEnv",
    )
    out.add_argument(
        "--chain-start-level",
        type=int,
        default=None,
        help="displayed level where chain episodes start (overrides --level; needs --chain)",
    )
    out.add_argument(
        "--chain-stop-level",
        type=int,
        default=None,
        help="stop a chain episode when this displayed level is reached (needs --chain)",
    )
    out.add_argument("--obs-mode", default="maze_turns")
    out.add_argument("--frame-skip", type=int, default=4)
    out.add_argument("--max-episode-steps", type=int, default=None)
    out.add_argument("--practice-prob", type=float, default=0.0)
    out.add_argument(
        "--near-deaths",
        type=float,
        metavar="SHARE",
        default=None,
        help="use SimPacmanLives and start SHARE of episodes near the policy's own lost lives",
    )
    out.add_argument("--num-envs", type=int, default=8)
    out.add_argument("--total-timesteps", type=int, default=500_000)
    out.add_argument("--seed", type=int, default=1)
    out.add_argument("--hidden-size", type=int, default=128)
    out.add_argument("--num-layers", type=int, default=1)
    out.add_argument("--sequence-length", type=int, default=16)
    out.add_argument("--learning-rate", type=float, default=2.5e-4)
    out.add_argument("--num-steps", type=int, default=256)
    out.add_argument("--update-epochs", type=int, default=4)
    out.add_argument("--num-minibatches", type=int, default=4)
    out.add_argument("--gamma", type=float, default=0.997)
    out.add_argument("--gae-lambda", type=float, default=0.95)
    out.add_argument("--clip-coef", type=float, default=0.2)
    out.add_argument("--ent-coef", type=float, default=0.01)
    out.add_argument("--vf-coef", type=float, default=0.5)
    out.add_argument("--max-grad-norm", type=float, default=0.5)
    out.add_argument("--no-anneal-lr", action="store_true")
    out.add_argument("--critic-warmup", type=int, default=0)
    out.add_argument("--device", default="auto")
    out.add_argument("--life-loss-ends-return", action="store_true")
    out.add_argument(
        "--normalize-rewards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="normalize rewards with a running mean and standard deviation",
    )
    out.add_argument("--reward-scale", type=float, default=1.0)
    out.add_argument("--reward-clip", type=float, default=10.0)
    out.add_argument("--reward-mode", choices=("env", "shaped"), default="env")
    out.add_argument("--dot-reward", type=float, default=1.0)
    out.add_argument("--ghost-reward", type=float, default=10.0)
    out.add_argument("--death-penalty", type=float, default=-20.0)
    out.add_argument("--clear-bonus", type=float, default=50.0)
    out.add_argument("--score-weight", type=float, default=0.0)
    out.add_argument("--step-cost", type=float, default=-0.01)
    out.add_argument("--sticky-start", type=float, default=0.0)
    out.add_argument("--sticky-end", type=float, default=0.25)
    out.add_argument("--start-delay-start", type=int, default=0)
    out.add_argument("--start-delay-end", type=int, default=30)
    out.add_argument(
        "--curriculum-warmup",
        type=float,
        default=1.0,
        help="fraction of training over which sticky/delay ramp, then hold at the end values",
    )
    out.add_argument("--resume", default=None)
    out.add_argument("--resume-logit-scale", type=float, default=1.0)
    out.add_argument("--checkpoint-every", type=int, default=50_000)
    out.add_argument("--out-dir", required=True)
    out.add_argument("--log-every", type=int, default=50_000)
    out.add_argument("--torch-threads", type=int, default=1)
    out.add_argument(
        "--no-gate",
        dest="gate",
        action="store_false",
        default=True,
        help="skip held-out gate evaluation and champion promotion at checkpoints",
    )
    out.add_argument("--gate-champion", type=Path, default=DEFAULT_CHAMPION)
    out.add_argument("--gate-seed-block", default="selection")
    out.add_argument("--gate-seed-count", type=int, default=20)
    out.add_argument("--gate-workers", type=int, default=4)
    out.add_argument("--gate-report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    out.add_argument("--gate-max-steps", type=int, default=30000)
    out.add_argument("--gate-mode", choices=("greedy", "sampled"), default="greedy")
    out.add_argument("--gate-sticky", type=float, default=0.25)
    out.add_argument("--gate-delay", type=int, default=30)
    out.add_argument(
        "--gate-log",
        type=Path,
        default=None,
        help="optional gate JSONL log path (default: <out-dir>/gate.jsonl)",
    )
    out.add_argument("--gate-run-name", default=None)
    return out


def gate_checkpoint(
    candidate: str | Path,
    args: argparse.Namespace,
    *,
    log_path: str | Path | None = None,
    evaluate_fn: Any = None,
) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    if log_path is None:
        log_path = args.gate_log
    if log_path is None:
        log_path = out_dir / "gate.jsonl"
    return run_gate(
        candidate,
        champion=args.gate_champion,
        board=args.board,
        random_directions=getattr(args, "random_directions_data", None),
        seed_block=args.gate_seed_block,
        seed_count=args.gate_seed_count,
        mode=args.gate_mode,
        sticky=args.gate_sticky,
        delay=args.gate_delay,
        max_steps=args.gate_max_steps,
        workers=args.gate_workers,
        report_dir=args.gate_report_dir,
        run_name=args.gate_run_name or out_dir.name,
        log=log_path,
        promote=True,
        evaluate_fn=evaluate_fn,
    )


def save_and_gate_checkpoint(
    step: int,
    model: Any,
    cfg: RecurrentPPOConfig,
    *,
    out_dir: Path,
    meta: dict[str, Any],
    args: argparse.Namespace,
    saved_steps: list[int],
    log_path: str | Path | None = None,
    evaluate_fn: Any = None,
) -> dict[str, Any] | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"step_{step:07d}.pt"
    save_checkpoint(str(path), model, cfg, meta=meta)
    saved_steps.append(step)
    print(f"saved {path}", flush=True)
    if not args.gate:
        return None
    return gate_checkpoint(path, args, log_path=log_path, evaluate_fn=evaluate_fn)


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if (args.chain_start_level is not None or args.chain_stop_level is not None) and not args.chain:
        parser().error("--chain-start-level and --chain-stop-level require --chain")
    if not 0.0 <= args.sticky_start <= 1.0 or not 0.0 <= args.sticky_end <= 1.0:
        parser().error("sticky probabilities must be in [0, 1]")
    if args.start_delay_start < 0 or args.start_delay_end < 0:
        parser().error("start delay values must be nonnegative")
    if args.curriculum_warmup <= 0.0:
        parser().error("curriculum warmup must be positive")
    if args.chain:
        start_level = resolved_level(args)
        if not 1 <= start_level <= 256:
            parser().error("chain start level must be in 1..256")
        if args.chain_stop_level is not None and args.chain_stop_level <= start_level:
            parser().error("--chain-stop-level must be greater than the chain start level")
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

    config = RecurrentPPOConfig(
        total_timesteps=args.total_timesteps,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        sequence_length=args.sequence_length,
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
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        normalize_rewards=args.normalize_rewards,
        reward_scale=args.reward_scale,
        reward_clip=args.reward_clip,
        seed=args.seed,
        device=args.device,
    )
    init_state_dict = None
    if args.resume:
        init_state_dict = resume_weights(args.resume, meta, args.resume_logit_scale)

    def schedule(progress: float, env: Any) -> dict[str, Any]:
        results = env.call("set_progress", progress)
        first = results[0] if results else {}
        return {
            "curriculum_progress": progress,
            "sticky_action_prob": first.get("sticky_action_prob"),
            "start_delay_max_frames": first.get("start_delay_max_frames"),
        }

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
                f"dots {stats['mean_dots_eaten']:5.1f} "
                f"cleared {stats['mean_levels_cleared']:.2f} "
                f"sticky {stats.get('sticky_action_prob', 0.0):.3f}",
                flush=True,
            )

    gate_log = args.gate_log if args.gate_log is not None else out_dir / "gate.jsonl"

    def on_checkpoint(step: int, model: Any, cfg: RecurrentPPOConfig) -> bool:
        save_and_gate_checkpoint(
            step,
            model,
            cfg,
            out_dir=out_dir,
            meta=meta,
            args=args,
            saved_steps=saved_steps,
            log_path=gate_log,
        )
        return False

    began = time.perf_counter()
    chain_note = (
        f" chain_start={resolved_level(args)} chain_stop={args.chain_stop_level}"
        if args.chain
        else ""
    )
    print(
        f"sim recurrent rl board={args.board} envs={args.num_envs} "
        f"steps={args.total_timesteps} level={resolved_level(args)} obs={args.obs_mode} "
        f"sticky={args.sticky_start}->{args.sticky_end} "
        f"delay={args.start_delay_start}->{args.start_delay_end} "
        f"reward={args.reward_mode} near_deaths={args.near_deaths} "
        f"random_directions={args.random_directions}"
        + chain_note
        + (f" resume={args.resume}" if args.resume else ""),
        flush=True,
    )
    try:
        model = train_recurrent(
            lambda: make_vector_env(args),
            config,
            log_fn=log_fn,
            on_update=on_update,
            on_checkpoint=on_checkpoint,
            checkpoint_every=args.checkpoint_every,
            init_state_dict=init_state_dict,
            schedule_fn=schedule,
        )
        if not saved_steps or saved_steps[-1] != last_update[0]:
            save_and_gate_checkpoint(
                last_update[0],
                model,
                config,
                out_dir=out_dir,
                meta=meta,
                args=args,
                saved_steps=saved_steps,
                log_path=gate_log,
            )
    finally:
        log_file.close()
    print(f"done in {time.perf_counter() - began:.1f}s", flush=True)


if __name__ == "__main__":
    main()
