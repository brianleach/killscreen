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
    rows.setdefault("scores", np.full((len(returns), len(game.actions)), np.nan, np.float32))
    return {**rows, "returns": returns, "live": live, "level": level}


def action_targets(actions: torch.Tensor, scores: torch.Tensor, temperature: float) -> torch.Tensor:
    """Probabilities to copy: shared by score where the planner scored the moves, else the action.

    Moves without a score are closed, so they get none.
    """
    chosen = nn.functional.one_hot(actions, scores.shape[1]).float()
    scored = scores.isfinite()
    shared = (scores.where(scored, -torch.inf) / temperature).softmax(1)
    return torch.where(scored.any(1, keepdim=True), shared, chosen)


def mirror(
    pixels: torch.Tensor,
    ram: torch.Tensor,
    targets: torch.Tensor,
    columns: list[int],
    swapped: list[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same moments with left and right exchanged. The maze is its own mirror image."""
    ram = ram.clone()
    # A sprite at x is drawn as far from the middle as one at 256 - x; RAM holds x / 255.
    ram[:, columns] = (256 / 255 - ram[:, columns]).clamp(0, 1)
    return pixels.flip(-1), ram, targets[:, swapped]


def shift(pixels: torch.Tensor, by: int) -> torch.Tensor:
    """Each stack moved up to `by` pixels each way, its edges repeated to fill the gap."""
    n, _, h, w = pixels.shape
    padded = nn.functional.pad(pixels.float(), (by,) * 4, mode="replicate")
    rows, cols = torch.randint(0, 2 * by + 1, (2, n, 1), device=pixels.device)
    rows = rows + torch.arange(h, device=pixels.device)
    cols = cols + torch.arange(w, device=pixels.device)
    each = torch.arange(n, device=pixels.device)[:, None, None]
    return (
        padded.transpose(1, 2)
        .transpose(2, 3)[each, rows[:, :, None], cols[:, None, :]]
        .permute(0, 3, 1, 2)
    )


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
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--augment", action="store_true", help="mirror half the examples and shift them all"
    )
    parser.add_argument(
        "--score-temperature",
        type=float,
        default=4.0,
        help="planner score gap, in dots, that makes a move e times less likely to be copied",
    )
    parser.add_argument(
        "--scored-only", action="store_true", help="train only on steps the planner scored"
    )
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
        for name in ("ram", "actions", "scores", "returns", "live", "level")
    }
    test, first = torch.from_numpy(test).to(device), torch.from_numpy(first).to(device)
    data["targets"] = action_targets(data["actions"], data["scores"], args.score_temperature)
    scored = data["scores"].isfinite().any(1)
    use = data["live"] & (scored | (not args.scored_only))
    train_rows = torch.nonzero(use & ~test).squeeze(1)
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
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, eps=1e-5, weight_decay=args.weight_decay
    )
    columns = [i for i, key in enumerate(games[0]["keys"].tolist()) if key.endswith("_x")]
    names = game.action_names()
    sides = {"left": "right", "right": "left"}
    swapped = [names.index(sides.get(name, name)) for name in names]

    def batch(rows: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"pixels": frames[stack_index(rows, first)], "ram": data["ram"][rows]}

    def report(update: int) -> None:
        with torch.no_grad():
            logits = torch.cat([model.actor(batch(rows)) for rows in test_rows.split(4096)])
        picked = logits.argmax(1)
        right = picked == data["actions"][test_rows]
        one = data["level"][test_rows] == 0
        worth = data["scores"][test_rows]
        lost = worth.nan_to_num(-torch.inf).amax(1) - worth.gather(1, picked[:, None]).squeeze(1)
        lost = lost[lost.isfinite()]
        print(
            json.dumps(
                {
                    "update": update,
                    "test_accuracy": round(right.float().mean().item(), 4),
                    "level_1_accuracy": round(right[one].float().mean().item(), 4),
                    "test_loss": round(
                        nn.functional.cross_entropy(logits, data["targets"][test_rows]).item(), 4
                    ),
                    # How much worse the picked move was than the planner's best, in dots.
                    "score_lost": round(lost.mean().item(), 3) if len(lost) else None,
                }
            ),
            flush=True,
        )

    common = torch.bincount(data["actions"][train_rows]).argmax()
    print("always the commonest action:", (data["actions"][test_rows] == common).float().mean())
    for update in range(1, args.updates + 1):
        optimizer.param_groups[0]["lr"] = args.learning_rate * (1 - (update - 1) / args.updates)
        rows = train_rows[torch.randint(len(train_rows), (args.batch,), device=device)]
        obs, targets = batch(rows), data["targets"][rows]
        if args.augment:
            pixels, ram = shift(obs["pixels"], 3), obs["ram"]
            flip = torch.rand(len(rows), device=device) < 0.5
            pixels[flip], flipped, targets[flip] = mirror(
                pixels[flip], ram[flip], targets[flip], columns, swapped
            )
            ram[flip] = flipped
            obs = {"pixels": pixels, "ram": ram}
        policy_loss = nn.functional.cross_entropy(model.actor(obs), targets)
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
