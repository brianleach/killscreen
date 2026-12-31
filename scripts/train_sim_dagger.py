"""Fine-tune a Pac-Man policy on simulator DAgger games with selectable correction rows.

The base checkpoint's actor is copied and trained; its critic is kept as it was.
Rows come from record_sim_dagger.py folders and the observation file is selected by
--obs-mode (default: infer from the rows, else maze_turns).  Training can use all
live rows, only rows where the base policy disagrees with the planner label, only
rows where the policy played, or rows near a lost life, with optional KL
regularization toward the base policy.  A checkpoint trained on a shorter prefix
view is widened with zero input weights.  Omit --resume to train from scratch.
Checkpoints are compatible with load_checkpoint and eval_sim_policy.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from killscreen.env import SIM_MAZE_VIEWS, maze_view_extends, resolve_game
from killscreen.ppo import (
    ActorCritic,
    PPOConfig,
    _space_from_meta,
    load_checkpoint,
    save_checkpoint,
    widen_inputs,
)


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


def load_rows(
    folders: list[Path], *, obs_mode: str = "maze_turns", death_window: int
) -> dict[str, np.ndarray]:
    obs, actions, scores, policy_played, near_death, live_list, level_list = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for folder in folders:
        for game in sorted(folder.glob("*/actions.npy")):
            directory = game.parent
            x = np.load(directory / f"{obs_mode}.npy")
            a = np.load(directory / "actions.npy")
            st = np.load(directory / "states.npy")
            sc = np.load(directory / "scores.npy")
            pp = (
                np.load(directory / "policy_played.npy")
                if (directory / "policy_played.npy").exists()
                else np.zeros(len(a), dtype=np.int8)
            )
            keys_path = directory / "keys.npy"
            keys = (
                [str(key) for key in np.load(keys_path, allow_pickle=True).tolist()]
                if keys_path.exists()
                else []
            )

            def column(name: str, default: int, names: list[str] = keys) -> int:
                return names.index(name) if name in names else default

            substate_col = column("level_substate", 1)
            death_col = column("death_flag", 2)
            lives_col = column("lives", 6)
            level_col = column("level", 0)
            n = len(a)
            live_path = directory / "live.npy"
            if live_path.exists():
                live = np.load(live_path).astype(bool)
            else:
                live = (st[:-1, substate_col] == 3) & (st[:-1, death_col] == 0)
            levels_path = directory / "levels.npy"
            if levels_path.exists():
                levels = np.load(levels_path).astype(np.int64)
            else:
                levels = st[:-1, level_col].astype(np.int64)
            near = np.zeros(n, dtype=bool)
            since = death_window + 1
            for i in range(n - 1, -1, -1):
                if (
                    st[i + 1, death_col] != 0
                    or st[i + 1, lives_col] < st[i, lives_col]
                ):
                    since = 0
                elif since <= death_window:
                    since += 1
                if since <= death_window:
                    near[i] = True
            obs.append(x)
            actions.append(a)
            scores.append(sc)
            policy_played.append(pp)
            near_death.append(near)
            live_list.append(live)
            level_list.append(levels)
    return {
        "obs": np.concatenate(obs).astype(np.float32),
        "actions": np.concatenate(actions).astype(np.int64),
        "scores": np.concatenate(scores).astype(np.float32),
        "policy_played": np.concatenate(policy_played).astype(bool),
        "near_death": np.concatenate(near_death),
        "live": np.concatenate(live_list),
        "levels": np.concatenate(level_list),
    }


def resolve_obs_mode(requested: str | None, folders: list[Path], resume_meta: dict | None) -> str:
    if requested is not None:
        if requested not in SIM_MAZE_VIEWS:
            raise SystemExit(f"unknown obs mode {requested!r}")
        return requested
    present = {
        path.stem
        for folder in folders
        for game in folder.glob("*/actions.npy")
        for path in game.parent.glob("*.npy")
        if path.stem in SIM_MAZE_VIEWS
    }
    if len(present) == 1:
        return present.pop()
    if resume_meta is not None and resume_meta.get("obs_mode") in present:
        return str(resume_meta["obs_mode"])
    if not present:
        return "maze_turns"
    raise SystemExit(f"examples hold several observation files {sorted(present)}; pass --obs-mode")


def default_meta(obs_mode: str, obs_dim: int, n_actions: int) -> dict:
    return {
        "game": "pacman",
        "obs_mode": obs_mode,
        "frame_skip": 4,
        "until_ready": False,
        "stack_frames": 4,
        "obs_size": [84, 84],
        "downscale": "area",
        "obs_shape": [obs_dim],
        "ram_dim": 0,
        "n_actions": n_actions,
    }


def prepare_resume(
    path: Path, old_model: ActorCritic, old_meta: dict, obs_mode: str, obs_dim: int
) -> tuple[ActorCritic, dict]:
    old_mode = old_meta.get("obs_mode")
    old_shape = old_meta.get("obs_shape")
    if not (isinstance(old_shape, (list, tuple)) and len(old_shape) == 1):
        raise SystemExit(f"{path} has obs_shape={old_shape}, not a vector view")
    old_dim = int(old_shape[0])
    if old_mode == obs_mode:
        if old_dim != obs_dim:
            raise SystemExit(
                f"{path} plays from {old_mode} with shape {old_shape}, rows are {obs_dim}"
            )
        return old_model, old_meta
    if not (0 < old_dim < obs_dim and maze_view_extends(old_mode, obs_mode)):
        raise SystemExit(
            f"{path} plays from {old_mode} with shape {old_shape}, "
            f"cannot resume on {obs_mode} [{obs_dim}]"
        )
    meta = old_meta | {"obs_mode": obs_mode, "obs_shape": [obs_dim]}
    model = ActorCritic(_space_from_meta(meta), int(meta["n_actions"]))
    model.load_state_dict(widen_inputs(old_model.state_dict(), obs_dim))
    print(
        f"widening resume checkpoint from obs_mode={old_mode} obs_shape={old_shape} "
        f"to obs_mode={obs_mode} obs_shape={[obs_dim]}",
        flush=True,
    )
    return model, meta


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--examples", type=Path, nargs="+", required=True)
    out.add_argument(
        "--obs-mode",
        default=None,
        help="observation file <obs-mode>.npy to load (default: infer from rows)",
    )
    out.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="checkpoint to start from; omit to train from scratch",
    )
    out.add_argument("--out", type=Path, required=True, help="final checkpoint path")
    out.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="also write step_N.pt next to --out every N updates",
    )
    out.add_argument("--updates", type=int, default=2000)
    out.add_argument("--batch", type=int, default=512)
    out.add_argument("--learning-rate", type=float, default=5e-5)
    out.add_argument("--weight-decay", type=float, default=0.0)
    out.add_argument("--seed", type=int, default=1)
    out.add_argument(
        "--mask",
        choices=(
            "all",
            "disagree",
            "policy",
            "policy_disagree",
            "near_death",
            "policy_near_death",
            "disagree_near_death",
            "policy_disagree_near_death",
        ),
        default="all",
    )
    out.add_argument(
        "--levels",
        default=None,
        help="only train on rows from these displayed levels (comma list or ranges)",
    )
    out.add_argument("--death-window", type=int, default=60)
    out.add_argument("--min-score", type=float, default=None)
    out.add_argument("--min-margin", type=float, default=None)
    out.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="KL(base || current) penalty on a batch of all live rows",
    )
    out.add_argument("--freeze-encoder", action="store_true")
    out.add_argument(
        "--score-temperature",
        type=float,
        default=None,
        help="soft targets from planner scores; default hard planner action labels",
    )
    return out


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    old_model = old_meta = None
    if args.resume is not None:
        old_model, old_meta = load_checkpoint(str(args.resume), device="cpu")
    obs_mode = resolve_obs_mode(args.obs_mode, args.examples, old_meta)
    data = load_rows(args.examples, obs_mode=obs_mode, death_window=args.death_window)
    game = resolve_game("pacman")
    if args.levels is not None:
        wanted = parse_levels(args.levels)
        keep = np.isin(data["levels"] + game.level_offset, wanted)
        data = {key: value[keep] for key, value in data.items()}
        if not len(data["actions"]):
            raise SystemExit(f"no rows from levels {wanted}")
    obs_dim = int(data["obs"].shape[1])
    n_actions = len(game.actions)
    if args.resume is not None:
        model, meta = prepare_resume(args.resume, old_model, old_meta, obs_mode, obs_dim)
    else:
        meta = default_meta(obs_mode, obs_dim, n_actions)
        model = ActorCritic(_space_from_meta(meta), n_actions)
    base = copy.deepcopy(model)
    base.eval()
    for param in base.parameters():
        param.requires_grad_(False)

    live = data["live"]
    obs = torch.from_numpy(data["obs"])
    actions = torch.from_numpy(data["actions"])
    with torch.no_grad():
        base_logits = torch.cat([base.actor(chunk) for chunk in obs.split(8192)])
    base_actions = base_logits.argmax(1).numpy()
    disagree = base_actions != data["actions"]
    live_idx = np.flatnonzero(live)
    mask = {
        "all": np.ones(len(live), dtype=bool),
        "disagree": disagree,
        "policy": data["policy_played"],
        "policy_disagree": disagree & data["policy_played"],
        "near_death": data["near_death"],
        "policy_near_death": data["near_death"] & data["policy_played"],
        "disagree_near_death": disagree & data["near_death"],
        "policy_disagree_near_death": disagree & data["near_death"] & data["policy_played"],
    }[args.mask] & live
    scores = torch.from_numpy(data["scores"])
    finite = scores.isfinite()
    top = scores.where(finite, -torch.inf).max(1).values
    sorted_scores = scores.where(finite, -torch.inf).sort(1, descending=True).values
    margin = sorted_scores[:, 0] - sorted_scores[:, 1]
    if args.min_score is not None:
        mask &= (top > args.min_score).numpy()
    if args.min_margin is not None:
        mask &= (margin > args.min_margin).numpy()
    rows = torch.from_numpy(np.flatnonzero(mask))
    if not len(rows):
        raise SystemExit(f"no rows selected by --mask {args.mask}")
    all_rows = torch.from_numpy(live_idx)

    targets = nn.functional.one_hot(actions, n_actions).float()
    if args.score_temperature is not None:
        shared = (scores.where(finite, -torch.inf) / args.score_temperature).softmax(1)
        targets = torch.where(finite.any(1, keepdim=True), shared, targets)
    base_probs = base_logits.softmax(1)

    model.train()
    model.critic.requires_grad_(False)
    if args.freeze_encoder:
        for param in model.actor[0].parameters():
            param.requires_grad_(False)
    trainable = [p for p in model.actor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, eps=1e-5, weight_decay=args.weight_decay
    )
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{len(live_idx)} live rows, {len(rows)} selected by {args.mask}, "
        f"base accuracy {float((base_actions[live] == data['actions'][live]).mean()):.4f}",
        flush=True,
    )
    for update in range(1, args.updates + 1):
        frac = 1.0 - (update - 1.0) / max(1, args.updates)
        optimizer.param_groups[0]["lr"] = frac * args.learning_rate
        picked = rows[torch.randint(len(rows), (args.batch,))]
        logits = model.actor(obs[picked])
        loss = nn.functional.cross_entropy(logits, targets[picked])
        if args.kl_coef > 0:
            other = all_rows[torch.randint(len(all_rows), (args.batch,))]
            other_logits = model.actor(obs[other])
            kl = (
                (
                    base_probs[other]
                    * (base_probs[other].clamp_min(1e-8).log() - other_logits.log_softmax(1))
                )
                .sum(1)
                .mean()
            )
            loss = loss + args.kl_coef * kl
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 0.5)
        optimizer.step()
        if update % max(1, args.updates // 10) == 0 or update == args.updates:
            with torch.no_grad():
                picked_logits = model.actor(obs[rows])
                acc = (picked_logits.argmax(1) == actions[rows]).float().mean().item()
            print(
                json.dumps(
                    {
                        "update": update,
                        "loss": round(float(loss.item()), 4),
                        "selected_accuracy": round(acc, 4),
                    }
                ),
                flush=True,
            )
        if args.checkpoint_every and update % args.checkpoint_every == 0:
            path = out_dir / f"step_{update:07d}.pt"
            config = PPOConfig(learning_rate=args.learning_rate, seed=args.seed)
            save_checkpoint(str(path), model, config, meta=meta)
    model.critic.requires_grad_(True)
    config = PPOConfig(learning_rate=args.learning_rate, seed=args.seed)
    save_checkpoint(str(args.out), model, config, meta=meta)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
