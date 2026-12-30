"""Train the spatial prior/value model for the L21+ Gumbel search prototype.

Uses the existing grid-view teacher and DAgger recordings. The actor copies the planner's
action targets; the value head learns survival-to-clear times dot progress.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from killscreen.env import resolve_game
from killscreen.spatial_prior import (
    SCALAR_DIM,
    SpatialPriorValue,
    grid_shape,
    save_spatial_prior,
    spatial_dim,
    survival_progress_values,
)


def action_targets(actions: np.ndarray, scores: np.ndarray, temperature: float) -> np.ndarray:
    rows = len(actions)
    chosen = np.zeros((rows, 5), dtype=np.float32)
    chosen[np.arange(rows), actions] = 1.0
    finite = np.isfinite(scores)
    any_finite = finite.any(1)
    if not any_finite.any():
        return chosen
    safe = np.where(finite, scores / temperature, -1e9).astype(np.float64)
    safe -= safe.max(1, keepdims=True)
    exp = np.where(finite, np.exp(safe), 0.0)
    totals = exp.sum(1, keepdims=True)
    probs = np.where(totals > 0, exp / np.maximum(totals, 1e-12), 0.0).astype(np.float32)
    return np.where(any_finite[:, None], probs, chosen)


def load_dataset(
    folders: list[Path], holdout: set[str], temperature: float, max_games: int | None
) -> dict[str, np.ndarray]:
    game = resolve_game("pacman")
    base_dim = 300
    planes_dim = spatial_dim("pacman")
    xs, targets, values, lives, is_test = [], [], [], [], []
    games = 0
    for root in folders:
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            if max_games is not None and games >= max_games:
                break
            grid_path = folder / "maze_turns_actions_history_buffer_search.npy"
            if not grid_path.exists():
                continue
            grid = np.load(grid_path, mmap_mode="r")
            if grid.shape[1] != base_dim + planes_dim + SCALAR_DIM:
                raise SystemExit(f"unexpected search feature width in {folder}: {grid.shape[1]}")
            x = np.asarray(grid[:, base_dim:], dtype=np.float32)
            keys = np.load(folder / "keys.npy")
            states = np.load(folder / "states.npy")
            actions = np.load(folder / "actions.npy")
            scores = np.load(folder / "scores.npy")
            live = np.load(folder / "live.npy").astype(bool)
            if not len(actions) == len(x):
                raise SystemExit(f"row count mismatch in {folder}")
            _survive, value = survival_progress_values(states, keys)
            xs.append(x)
            targets.append(action_targets(actions, scores, temperature))
            values.append(value)
            lives.append(live)
            is_test.append(np.full(len(actions), folder.name in holdout, dtype=bool))
            games += 1
    if not xs:
        raise SystemExit("no grid games found")
    del game
    return {
        "obs": np.concatenate(xs),
        "targets": np.concatenate(targets),
        "values": np.concatenate(values),
        "live": np.concatenate(lives),
        "test": np.concatenate(is_test),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--examples", type=Path, nargs="+", required=True)
    parser.add_argument("--holdout", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--hidden", type=int, default=256)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_dataset(args.examples, set(args.holdout), args.temperature, args.max_games)
    obs = torch.from_numpy(data["obs"])
    targets = torch.from_numpy(data["targets"])
    values = torch.from_numpy(data["values"])
    live = torch.from_numpy(data["live"])
    test = torch.from_numpy(data["test"])
    train_rows = torch.nonzero(live & ~test).squeeze(1)
    test_rows = torch.nonzero(live & test).squeeze(1)
    print(
        f"{len(obs)} rows, {len(train_rows)} train, {len(test_rows)} test, "
        f"obs_dim={obs.shape[1]}, device={device}",
        flush=True,
    )
    height, width = grid_shape("pacman")
    model = SpatialPriorValue(
        height, width, SCALAR_DIM, channels=args.channels, hidden=args.hidden
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    generator = torch.Generator().manual_seed(args.seed)
    began = time.perf_counter()
    for update in range(1, args.updates + 1):
        optimizer.param_groups[0]["lr"] = args.learning_rate * (1.0 - (update - 1) / args.updates)
        rows = train_rows[torch.randint(len(train_rows), (args.batch,), generator=generator)]
        batch_obs = obs[rows].to(device)
        logits, predicted = model(batch_obs)
        log_probs = nn.functional.log_softmax(logits, dim=-1)
        policy_loss = -(targets[rows].to(device) * log_probs).sum(dim=1).mean()
        value_loss = nn.functional.mse_loss(predicted, values[rows].to(device))
        loss = policy_loss + args.value_weight * value_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update == 1 or update % 100 == 0 or update == args.updates:
            with torch.no_grad():
                test_obs = obs[test_rows].to(device)
                test_logits, test_value = model(test_obs)
                predicted = test_logits.argmax(1)
                expected = targets[test_rows].to(device).argmax(1)
                accuracy = (predicted == expected).float().mean()
                test_value_loss = nn.functional.mse_loss(test_value, values[test_rows].to(device))
            print(
                f"update {update}: loss {loss.item():.4f} "
                f"(policy {policy_loss.item():.4f}, value {value_loss.item():.4f}) "
                f"test_acc {accuracy.item():.3f} test_value_mse {test_value_loss.item():.4f} "
                f"elapsed {time.perf_counter() - began:.1f}s",
                flush=True,
            )
    meta = {
        "game": "pacman",
        "obs": "grid_scalar",
        "height": height,
        "width": width,
        "scalar_dim": SCALAR_DIM,
        "updates": args.updates,
        "examples": [str(p) for p in args.examples],
        "holdout": args.holdout,
    }
    save_spatial_prior(args.out, model, meta)
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
