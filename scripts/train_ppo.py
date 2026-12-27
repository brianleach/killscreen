"""Train PPO on a Killscreen game with a champion/candidate gate.

Usage:
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/train_ppo.py \
      --obs-mode pixels+ram --total-timesteps 2000000
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from functools import partial
from pathlib import Path

from killscreen.dkong_rivet_route import RivetScreen
from killscreen.dkong_rivet_view import rivet_feature_count, rivet_feature_counts
from killscreen.dkong_route import BarrelScreen, BarrelStarts
from killscreen.env import MAZE_MODES, MAZE_VIEWS, resolve_game, view_timing
from killscreen.eval import (
    checkpoint_policy,
    compare_summaries,
    env_settings,
    evaluate_policy,
    game_counts,
    gate_report,
    mark_games,
    parse_seeds,
)
from killscreen.features import (
    BARREL_VIEWS,
    barrel_feature_count,
    qbert_feature_count,
    widens_to,
)
from killscreen.frogger_ahead import FROGGER_VIEWS, frogger_view_size
from killscreen.pacman_lives import PacmanLives
from killscreen.pacman_start import FIRST_LEVEL, KILLSCREEN, PacmanStart
from killscreen.ppo import (
    PPOConfig,
    auto_device,
    join_checkpoints,
    load_checkpoint,
    save_checkpoint,
    train,
    widen_inputs,
)
from killscreen.vec import make_vector_env

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"
RUN_DIR = ROOT / "runs"
REPORT_DIR = ROOT / "reports"
# The exit code of a run that its --gate-mark ended. A crash gives 1 and a wrong option 2.
MARK_MISSED = 3


def saved_starts(folder: str) -> list[Path]:
    found = sorted(Path(folder).resolve().glob("*.sta"))
    if not found:
        raise SystemExit(f"no .sta files in {folder}")
    return found


def training_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="pacman")
    parser.add_argument(
        "--obs-mode",
        default="pixels+ram",
        choices=[
            "pixels",
            "pixels+ram",
            *MAZE_MODES,
            *BARREL_VIEWS,
            "rivets",
            *FROGGER_VIEWS,
            "qbert",
        ],
    )
    parser.add_argument("--frame-skip", type=int, help="default: what the view was made for")
    parser.add_argument("--stack-frames", type=int, default=4)
    parser.add_argument("--obs-size", default="84x84")
    parser.add_argument("--downscale", default="area", choices=["area", "nearest"])
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--num-steps", type=int, default=128)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--num-minibatches", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--sticky-action-prob", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument(
        "--practice-prob",
        type=float,
        default=0.0,
        help="chance that a training episode starts from a state saved late in a board",
    )
    parser.add_argument(
        "--life-loss-ends-return",
        action="store_true",
        help="count nothing earned after a lost life towards the moves before it",
    )
    parser.add_argument(
        "--barrel-screen",
        action="store_true",
        help="Donkey Kong: train on the first screen alone, paid for following the way up",
    )
    parser.add_argument(
        "--rivet-screen",
        type=Path,
        metavar="ARRIVALS",
        help="Donkey Kong: train on the rivet screen alone, from the states in this folder",
    )
    parser.add_argument(
        "--partly-cleared",
        type=float,
        default=0.5,
        help="with --rivet-screen: share of episodes that start with some rivets taken",
    )
    parser.add_argument(
        "--barrel-net", help="with --rivet-screen: checkpoint that plays the barrels in the gate"
    )
    parser.add_argument(
        "--starts",
        default=None,
        help="with --barrel-screen or --rivet-screen: folder of machines saved just before "
        "lives were lost",
    )
    parser.add_argument(
        "--start-prob",
        type=float,
        help="with --starts: share of training episodes that start from a saved machine",
    )
    parser.add_argument(
        "--near-deaths",
        type=float,
        metavar="SHARE",
        help="Pac-Man: pay for dots, clears and lost lives alone, and start this share of the "
        "episodes just before lives the env lost",
    )
    parser.add_argument(
        "--pacman-level",
        type=int,
        help="Pac-Man: start fresh training episodes on a fresh board of this displayed level",
    )
    parser.add_argument(
        "--levels",
        default="1",
        help="with --starts: levels whose barrel screens the whole games play, by turns: 1,1,2,3",
    )
    parser.add_argument(
        "--critic-warmup", type=int, default=0, help="updates that train the critic alone"
    )
    parser.add_argument(
        "--no-gate", action="store_true", help="save checkpoints without playing gate games"
    )
    parser.add_argument(
        "--gate-mark",
        nargs=3,
        metavar=("COUNT", "GAMES", "STEP"),
        help="end the run at the first gate from STEP on with fewer than GAMES games that reach "
        f"COUNT, one of {', '.join(game_counts([]))}; the exit code is then {MARK_MISSED}",
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", default=None, help="checkpoint to initialize weights from")
    parser.add_argument(
        "--resume-logit-scale",
        type=float,
        default=1.0,
        help="multiply the resumed actor's last layer: above 1, sampled play is nearer greedy play",
    )
    parser.add_argument("--checkpoint-every", type=int, default=500_000)
    parser.add_argument("--gate-seeds", default="10000-10019")
    parser.add_argument("--gate-sticky-action-prob", type=float, default=0.25)
    parser.add_argument("--gate-start-delay-max-frames", type=int, default=30)
    parser.add_argument("--max-eval-steps", type=int, default=6000)
    parser.add_argument(
        "--gate-stop-after-level",
        type=int,
        help="end each gate game once this displayed level is cleared",
    )
    return parser


def training_env(args: argparse.Namespace) -> dict:
    """The wrapper and the settings of the training envs, which check_reward.py plays too."""
    game_def = resolve_game(args.game)
    if args.barrel_screen and "mario_x" not in game_def.ram:
        raise SystemExit(f"--barrel-screen is for Donkey Kong, not {game_def.name}")
    if len({args.obs_mode == "rivets", bool(args.rivet_screen), bool(args.barrel_net)}) > 1:
        raise SystemExit("--obs-mode rivets, --rivet-screen and --barrel-net go together")
    if args.rivet_screen and args.barrel_screen:
        raise SystemExit("train on --barrel-screen or --rivet-screen, not both")
    if args.near_deaths is not None and "level_substate" not in game_def.ram:
        raise SystemExit(f"--near-deaths is for Pac-Man, not {game_def.name}")
    wrapper = BarrelScreen if args.barrel_screen else None
    if args.near_deaths is not None:
        wrapper = partial(PacmanLives, start_prob=args.near_deaths)
    if args.pacman_level is not None:
        if game_def.mame_set != "pacman":
            raise SystemExit(f"--pacman-level is for Pac-Man, not {game_def.name}")
        if not FIRST_LEVEL <= args.pacman_level <= KILLSCREEN:
            raise SystemExit(f"--pacman-level must be {FIRST_LEVEL} to {KILLSCREEN}")
        start = partial(
            PacmanStart, level=args.pacman_level, delay_max_frames=args.start_delay_max_frames
        )
        if wrapper is None:
            wrapper = start
        else:
            inner = wrapper

            def both(env):
                return inner(start(env))

            wrapper = both
    if args.rivet_screen:
        arrivals = sorted(args.rivet_screen.glob("*.sta"))
        if not arrivals:
            raise SystemExit(f"no saved arrivals in {args.rivet_screen}: run save_arrivals.py")
        wrapper = partial(
            RivetScreen,
            arrivals=arrivals,
            partly=args.partly_cleared,
            starts=saved_starts(args.starts) if args.starts else [],
            start_prob=args.start_prob,
        )
    if args.starts and not (args.barrel_screen or args.rivet_screen):
        raise SystemExit("--starts needs --barrel-screen or --rivet-screen")
    if args.starts and args.start_prob is None:
        raise SystemExit("--starts needs --start-prob")
    if args.starts and args.barrel_screen:
        levels = [int(level) for level in args.levels.split(",")]
        wrapper = partial(
            BarrelStarts, starts=args.starts, start_prob=args.start_prob, levels=levels
        )
    timing = view_timing(args.obs_mode)
    if args.frame_skip:
        timing = timing | {"frame_skip": args.frame_skip}
    obs_h, obs_w = (int(x) for x in args.obs_size.split("x"))
    return {
        "wrapper": wrapper,
        "obs_mode": args.obs_mode,
        **timing,
        "stack_frames": args.stack_frames,
        "obs_size": (obs_h, obs_w),
        "downscale": args.downscale,
        "sticky_action_prob": args.sticky_action_prob,
        "start_delay_max_frames": (
            0 if args.pacman_level is not None else args.start_delay_max_frames
        ),
        "practice_prob": args.practice_prob,
    }


def main() -> None:
    parser = training_parser()
    args = parser.parse_args()
    gate_seeds = parse_seeds(args.gate_seeds)
    if args.gate_mark:
        if args.no_gate:
            parser.error("--gate-mark needs the gate games that --no-gate leaves out")
        count, needed, mark_step = args.gate_mark
        try:
            needed, mark_step = mark_games(count, needed, len(gate_seeds)), int(mark_step)
        except ValueError as error:
            parser.error(f"--gate-mark: {error}")

    env_kwargs = training_env(args)
    game_def = resolve_game(args.game)
    champion_path = CHECKPOINT_DIR / f"{game_def.name}_champion.pt"
    if args.rivet_screen:
        if Path(args.barrel_net).resolve() == champion_path.resolve():
            # A promoted candidate is a joined checkpoint, which cannot be joined again.
            raise SystemExit(
                f"--barrel-net is {champion_path}, which the gate may overwrite: give a copy"
            )
        barrel_mode = load_checkpoint(args.barrel_net)[1]["obs_mode"]
        if barrel_mode not in BARREL_VIEWS:
            raise SystemExit(f"--barrel-net plays from {barrel_mode}, not a barrel view")
    run_name = (
        args.run_name or f"{game_def.name}_{args.obs_mode.replace('+', '_')}_{int(time.time())}"
    )
    ckpt_dir = CHECKPOINT_DIR / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = RUN_DIR / run_name / "train.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    config = PPOConfig(
        total_timesteps=args.total_timesteps,
        learning_rate=args.learning_rate,
        num_steps=args.num_steps,
        update_epochs=args.update_epochs,
        num_minibatches=args.num_minibatches,
        gamma=args.gamma,
        ent_coef=args.ent_coef,
        clip_coef=args.clip_coef,
        seed=args.seed,
        life_loss_ends_return=args.life_loss_ends_return,
        critic_warmup=args.critic_warmup,
    )

    log_file = log_path.open("a")

    def log_fn(record: dict) -> None:
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    if champion_path.exists():
        # Found out now, not by the first gate hours into the run.
        _, champion_meta = load_checkpoint(str(champion_path))
        shape = champion_meta["obs_shape"]
        mode = champion_meta["obs_mode"].split("+")[0]
        barrels = shape[mode] if isinstance(shape, dict) else shape
        if mode in BARREL_VIEWS and barrels != [barrel_feature_count(mode, len(game_def.actions))]:
            raise SystemExit(f"{champion_path} plays from an older {mode} view: move it away")

    run_meta = {
        "game": args.game,
        "obs_mode": args.obs_mode,
        "frame_skip": env_kwargs["frame_skip"],
        "until_ready": env_kwargs["until_ready"],
        "stack_frames": args.stack_frames,
        "obs_size": list(env_kwargs["obs_size"]),
        "downscale": args.downscale,
        "obs_shape": [barrel_feature_count(args.obs_mode, len(game_def.actions))]
        if args.obs_mode in BARREL_VIEWS
        else [rivet_feature_count()]
        if args.obs_mode == "rivets"
        else [frogger_view_size(args.obs_mode)]
        if args.obs_mode in FROGGER_VIEWS
        else [qbert_feature_count()]
        if args.obs_mode == "qbert"
        else [MAZE_VIEWS[args.obs_mode][1](game_def)]
        if args.obs_mode in MAZE_VIEWS
        else [args.stack_frames, *env_kwargs["obs_size"]],
        "ram_dim": len(game_def.feature_fields()) if args.obs_mode == "pixels+ram" else 0,
        "n_actions": len(game_def.actions),
        "start_level": args.pacman_level,
    }

    eval_device = auto_device()

    def eval_checkpoint(path: Path, label: str) -> dict:
        model, meta = load_checkpoint(str(path), device=eval_device)
        settings = env_settings(meta)
        if args.pacman_level is not None:
            settings["start_level"] = args.pacman_level
        summary = evaluate_policy(
            meta["game"],
            lambda seed: checkpoint_policy(model, device=eval_device),
            gate_seeds,
            **settings,
            sticky_action_prob=args.gate_sticky_action_prob,
            start_delay_max_frames=args.gate_start_delay_max_frames,
            max_steps=args.max_eval_steps,
            stop_after_level=args.gate_stop_after_level,
        )
        summary["label"] = label
        return summary

    mark_missed = False

    def on_checkpoint(step: int, model, cfg: PPOConfig) -> bool:
        nonlocal mark_missed
        cand_path = ckpt_dir / f"step_{step:07d}.pt"
        save_checkpoint(str(cand_path), model, cfg, meta=run_meta)
        if args.rivet_screen:
            # The gate plays full games, which need the barrel net too.
            nets = {barrel_mode: args.barrel_net, "rivets": str(cand_path)}
            cand_path = ckpt_dir / f"step_{step:07d}_joined.pt"
            join_checkpoints(nets, str(cand_path))
        if args.no_gate:
            return False
        candidate = eval_checkpoint(cand_path, str(cand_path.relative_to(ROOT)))
        champion = None
        champion_label = None
        if champion_path.exists():
            champion = eval_checkpoint(champion_path, f"checkpoints/{champion_path.name}")
            champion_label = champion["label"]
        promote, reason = compare_summaries(candidate, champion)
        report = gate_report(
            candidate["label"], candidate, champion_label, champion, promote, reason, gate_seeds
        )
        report_path = REPORT_DIR / f"{run_name}_gate_step{step:07d}.md"
        report_path.write_text(report)
        if promote:
            shutil.copyfile(cand_path, champion_path)
        summary = {
            "type": "gate",
            "step": step,
            "promote": promote,
            "reason": reason,
            "candidate": {k: v for k, v in candidate.items() if k != "episodes"},
            "champion": {k: v for k, v in champion.items() if k != "episodes"}
            if champion
            else None,
            "report": str(report_path.relative_to(ROOT)),
        }
        log_fn(summary)
        print(
            f"[gate step {step}] promote={promote} ({reason}); "
            f"cand level {candidate['mean_highest_level']:.2f} score {candidate['mean_score']:.0f}",
            flush=True,
        )
        if args.gate_mark and step >= mark_step and candidate[count] < needed:
            mark_missed = True
            reason = f"{count} in {candidate[count]} of {len(gate_seeds)} gate games"
            reason += f", {needed} asked from step {mark_step} on"
            log_fn({"type": "mark_missed", "step": step, "reason": reason})
            print(f"[gate step {step}] the run ends here: {reason}", flush=True)
        return mark_missed

    def on_update(step: int, stats: dict) -> None:
        if step % (config.num_steps * args.num_envs * 10) == 0:
            print(
                f"step {step:>9d} sps {stats['sps']:>5d} "
                f"ep_return {stats['mean_return']:8.1f} score {stats['mean_score']:7.1f} "
                f"level {stats['mean_highest_level']:.2f} (max {stats['max_highest_level']:.0f}) "
                f"dots {stats['mean_dots_eaten']:5.1f} ghosts {stats['mean_ghosts_eaten']:.2f}",
                flush=True,
            )

    def env_fn():
        return make_vector_env(args.game, num_envs=args.num_envs, **env_kwargs)

    init_state_dict = None
    if args.resume:
        model, meta = load_checkpoint(args.resume, device="cpu")
        weights = model.state_dict()
        if widens_to(meta, args.obs_mode) or (
            args.obs_mode == meta["obs_mode"] == "rivets"
            and meta["obs_shape"][0] in rivet_feature_counts()
        ):
            weights = widen_inputs(weights, run_meta["obs_shape"][0])
            meta |= {key: run_meta[key] for key in ("obs_mode", "obs_shape")}
        for key in (
            "obs_mode",
            "frame_skip",
            "until_ready",
            "stack_frames",
            "obs_size",
            "downscale",
            "obs_shape",
        ):
            if meta.get(key) != run_meta[key]:
                raise SystemExit(
                    f"--resume checkpoint has {key}={meta.get(key)!r}, args give {run_meta[key]!r}"
                )
        init_state_dict = weights
        for name in ("actor.1.weight", "actor.1.bias"):
            init_state_dict[name] = init_state_dict[name] * args.resume_logit_scale

    print(
        f"run {run_name}: game={args.game} obs={args.obs_mode} envs={args.num_envs} "
        f"steps={args.total_timesteps} device={eval_device}"
        + (f" resume={args.resume}" if args.resume else ""),
        flush=True,
    )
    try:
        train(
            env_fn,
            config,
            log_fn=log_fn,
            on_update=on_update,
            on_checkpoint=on_checkpoint,
            checkpoint_every=args.checkpoint_every,
            init_state_dict=init_state_dict,
        )
    finally:
        log_file.close()
    if mark_missed:
        sys.exit(MARK_MISSED)


if __name__ == "__main__":
    main()
