"""Train a policy to copy recorded players or the planner, as a starting point for PPO.

The actor learns the recorded actions, the critic the discounted rewards that
followed under the game's reward. Reads the output of import_recordings.py or
plan_games.py and writes a checkpoint for `train_ppo.py --resume`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from killscreen.env import resolve_game
from killscreen.ppo import (
    ActorCritic,
    PPOConfig,
    _space_from_meta,
    auto_device,
    load_checkpoint,
    save_checkpoint,
)
from killscreen.reward import compute_reward

STACK = 4


def load_game_rows(folder: Path, game, gamma: float) -> dict[str, np.ndarray]:
    rows = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
    keys = rows["keys"].tolist()
    states = [dict(zip(keys, s, strict=True)) for s in rows["states"].tolist()]
    total, returns = 0.0, np.zeros(len(states) - 1, dtype=np.float32)
    for i in range(len(returns) - 1, -1, -1):
        total = compute_reward(states[i], states[i + 1], game.reward) + gamma * total
        returns[i] = total
    live = np.array([s["level_substate"] == 3 and not s["death_flag"] for s in states[:-1]])
    level = np.array([s["level"] for s in states[:-1]])
    return {**rows, "returns": returns, "live": live, "level": level}


def examples_downscale(games: list[dict[str, np.ndarray]]) -> str:
    found = {g["downscale"].item() for g in games}
    if len(found) != 1:
        raise SystemExit(f"examples were made with different downscale settings: {sorted(found)}")
    return found.pop()


def stack_index(rows: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """Rows of the frames the env stacks at each row, oldest first.

    `first` is the first row of each row's game, which stands in for the frames
    before it, as the env repeats its first frame on reset.
    """
    back = torch.arange(STACK - 1, -1, -1, device=rows.device)
    return torch.maximum(rows[:, None] - back, first[rows][:, None])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, required=True)
    parser.add_argument("--holdout", nargs="+", required=True, help="games kept for testing")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="checkpoint to start from")
    parser.add_argument("--game", default="pacman")
    parser.add_argument("--updates", type=int, default=20_000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    device = auto_device()
    torch.manual_seed(args.seed)
    game = resolve_game(args.game)

    folders = sorted(p.parent for p in args.examples.glob("*/actions.npy"))
    missing = set(args.holdout) - {f.name for f in folders}
    if missing:
        raise SystemExit(f"no such game: {sorted(missing)}")
    games = [load_game_rows(f, game, args.gamma) for f in folders]
    held_out = [f.name in args.holdout for f in folders]
    test = np.concatenate(
        [np.full(len(g["live"]), out) for g, out in zip(games, held_out, strict=True)]
    )
    first = np.concatenate(
        [np.full(len(g["live"]), start) for g, start in zip(games, _starts(games), strict=True)]
    )
    frames = torch.cat([torch.from_numpy(np.array(g["frames"])) for g in games]).to(device)
    data = {
        name: torch.from_numpy(np.concatenate([g[name] for g in games])).to(device)
        for name in ("ram", "actions", "returns", "live", "level")
    }
    test, first = torch.from_numpy(test).to(device), torch.from_numpy(first).to(device)
    train_rows = torch.nonzero(data["live"] & ~test).squeeze(1)
    test_rows = torch.nonzero(data["live"] & test).squeeze(1)
    print(f"{len(folders)} games, {len(train_rows)} training steps, {len(test_rows)} test steps")

    size = list(frames.shape[1:])
    meta = {
        "game": args.game,
        "obs_mode": "pixels+ram",
        "frame_skip": 4,
        "stack_frames": STACK,
        "obs_size": size,
        "downscale": examples_downscale(games),
        "obs_shape": [STACK, *size],
        "ram_dim": data["ram"].shape[1],
        "n_actions": len(game.actions),
    }
    model = ActorCritic(_space_from_meta(meta), meta["n_actions"]).to(device)
    if args.resume:
        start, start_meta = load_checkpoint(str(args.resume), device=device)
        if start_meta["downscale"] != meta["downscale"]:
            raise SystemExit("checkpoint and examples use different downscale settings")
        model.load_state_dict(start.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, eps=1e-5)

    def batch(rows: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"pixels": frames[stack_index(rows, first)], "ram": data["ram"][rows]}

    def report(update: int) -> None:
        with torch.no_grad():
            right = torch.cat(
                [
                    model.actor(batch(rows)).argmax(1) == data["actions"][rows]
                    for rows in test_rows.split(4096)
                ]
            )
        one = data["level"][test_rows] == 0
        print(
            json.dumps(
                {
                    "update": update,
                    "test_accuracy": round(right.float().mean().item(), 4),
                    "level_1_accuracy": round(right[one].float().mean().item(), 4),
                }
            ),
            flush=True,
        )

    common = torch.bincount(data["actions"][train_rows]).argmax()
    print("always the commonest action:", (data["actions"][test_rows] == common).float().mean())
    for update in range(1, args.updates + 1):
        optimizer.param_groups[0]["lr"] = args.learning_rate * (1 - (update - 1) / args.updates)
        rows = train_rows[torch.randint(len(train_rows), (args.batch,), device=device)]
        obs = batch(rows)
        policy_loss = nn.functional.cross_entropy(model.actor(obs), data["actions"][rows])
        value_loss = 0.5 * ((model.get_value(obs) - data["returns"][rows]) ** 2).mean()
        optimizer.zero_grad()
        (policy_loss + 0.5 * value_loss).backward()
        nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
        nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5)
        optimizer.step()
        if update % max(1, args.updates // 10) == 0:
            report(update)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(str(args.out), model, PPOConfig(gamma=args.gamma, seed=args.seed), meta=meta)
    print(f"saved {args.out}")


def _starts(games: list[dict[str, np.ndarray]]) -> list[int]:
    return np.cumsum([0] + [len(g["live"]) for g in games[:-1]]).tolist()


if __name__ == "__main__":
    main()
