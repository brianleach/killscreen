"""Train a policy to copy recorded players or the planner, as a starting point for PPO.

The actor learns the recorded actions, or shares its choice among the moves the
planner scored, and the critic the discounted rewards that followed under the
game's reward. Reads the output of import_recordings.py or
plan_games.py and writes a checkpoint for `train_ppo.py --resume`.

Donkey Kong games without frames train a policy for the barrel screen alone: the view
comes from the saved states, the critic learns the `train_ppo.py --barrel-screen` reward
up to the next lost life, and the actor always copies the recorded action. The saved
actor and critic are each the ones that did best on the held-out games. --barrel-view picks
one of the wider barrel views. --rivet-screen
trains one for the rivet screen in the same way, from its rows of the same games, and
--elevator-screen or --conveyor-screen one for that screen. --jr-screen trains one for a screen of
Donkey Kong Jr. in the same way.

A folder with a `learn.npy` is a part of a game: only its rows marked True teach the actor, and
none teach the critic, as what followed is not known.

Frogger's view also comes from the saved states. Its scores are chances to get home, so
moves are worth much less apart than Pac-Man's: see --score-temperature.

Q*bert's view comes from the saved states too. Rows without a score are left out, and the rows
of a very long round count for less.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from killscreen.dkong_conveyor_route import conveyor_reward, on_conveyors
from killscreen.dkong_conveyor_view import ConveyorView
from killscreen.dkong_elevator_route import elevator_reward, on_elevators
from killscreen.dkong_elevator_view import ElevatorView, elevator_feature_counts
from killscreen.dkong_rivet_route import MOVES, on_rivets, rivet_reward
from killscreen.dkong_rivet_view import RivetView
from killscreen.dkong_route import playing, screen_reward
from killscreen.dkongjr_views import JR_SCREENS
from killscreen.env import maze_view_extends, resolve_game, view_timing
from killscreen.features import (
    BARREL_VIEWS,
    QBERT_HOPS,
    QBERT_LIVES_ON,
    DkongWideView,
    QbertView,
    widens_to,
)
from killscreen.frogger_ahead import FROGGER_VIEWS
from killscreen.ppo import (
    ActorCritic,
    PPOConfig,
    _space_from_meta,
    auto_device,
    load_checkpoint,
    save_checkpoint,
    widen_inputs,
)
from killscreen.qbert_planner import LIFE
from killscreen.reward import compute_reward

STACK = 4
# The stick does nothing in the air, so what was held there says little.
JUMPING_WEIGHT = 0.1
SCORE_TEMPERATURE = {"maze": 4.0, "qbert": 1.5} | dict.fromkeys(FROGGER_VIEWS, 0.001)
# A Q*bert round counts as this many choices at most. Nine in ten take fewer; the rest are
# mostly the planner putting off its last cubes.
QBERT_ROUND = 500
# How far a hop without a score counts below the worst one with a score: two cubes.
UNSCORED = 20.0


def jump_weights(states: list[dict[str, int]]) -> np.ndarray:
    return np.array(
        [JUMPING_WEIGHT if s["mario_jumping"] else 1.0 for s in states[:-1]], dtype=np.float32
    )


def barrel_screen_rows(
    states: list[dict[str, int]], held: np.ndarray, gamma: float, mode: str
) -> dict[str, np.ndarray]:
    kind = BARREL_VIEWS[mode]
    if issubclass(kind, DkongWideView):
        view = kind(len(MOVES))
        seen = np.stack([view.observe(s, a) for s, a in zip(states[:-1], held, strict=True)])
    else:
        view = kind()
        seen = np.stack([view.observe(s) for s in states[:-1]])
    total, returns = 0.0, np.zeros(len(seen), dtype=np.float32)
    for i in range(len(returns) - 1, -1, -1):
        before, after = states[i], states[i + 1]
        if after["lives"] < before["lives"] or after["screen"] != before["screen"]:
            total = 0.0
        total = screen_reward(before, after) + gamma * total
        returns[i] = total
    return {
        mode: seen,
        "returns": returns,
        "live": np.array([playing(s) and s["screen"] == 1 for s in states[:-1]]),
        "weight": jump_weights(states),
    }


def rivet_screen_rows(
    states: list[dict[str, int]], held: np.ndarray, gamma: float
) -> dict[str, np.ndarray]:
    view = RivetView()
    seen = np.stack([view.observe(s, MOVES[a]) for s, a in zip(states[:-1], held, strict=True)])
    live = np.array([on_rivets(s) for s in states[:-1]])
    total, returns = 0.0, np.zeros(len(seen), dtype=np.float32)
    for i in reversed(np.flatnonzero(live)):
        reward, over = rivet_reward(states[i], states[i + 1])
        total = reward + (0.0 if over else gamma * total)
        returns[i] = total
    return {"rivets": seen, "returns": returns, "live": live, "weight": jump_weights(states)}


def elevator_screen_rows(
    states: list[dict[str, int]], held: np.ndarray, gamma: float
) -> dict[str, np.ndarray]:
    view = ElevatorView()
    seen = np.stack([view.observe(s, MOVES[a]) for s, a in zip(states[:-1], held, strict=True)])
    live = np.array([on_elevators(s) for s in states[:-1]])
    total, returns = 0.0, np.zeros(len(seen), dtype=np.float32)
    for i in reversed(np.flatnonzero(live)):
        reward, over = elevator_reward(states[i], states[i + 1])
        total = reward + (0.0 if over else gamma * total)
        returns[i] = total
    # What is held in the air over the down lift moves him on it at once, so jumps count in full.
    weight = np.ones(len(live), dtype=np.float32)
    return {"elevators": seen, "returns": returns, "live": live, "weight": weight}


def conveyor_screen_rows(
    states: list[dict[str, int]], actions: np.ndarray, held: np.ndarray, gamma: float
) -> dict[str, np.ndarray]:
    view = ConveyorView()
    seen = np.stack([view.observe(s, MOVES[a]) for s, a in zip(states[:-1], held, strict=True)])
    live = np.array([on_conveyors(s) for s in states[:-1]])
    total, returns = 0.0, np.zeros(len(seen), dtype=np.float32)
    for i in reversed(np.flatnonzero(live)):
        reward, over = conveyor_reward(states[i], states[i + 1])
        total = reward + (0.0 if over else gamma * total)
        returns[i] = total
    # The planner waits on a ladder with any move that does nothing there. As six labels against
    # one for "up", waiting is never the commonest, and the net climbs into what it sees coming.
    climbing = np.array([bool(s["mario_on_ladder"]) for s in states[:-1]])
    waits = climbing & ~np.isin(actions, [MOVES.index("up"), MOVES.index("down")])
    return {
        "conveyors": seen,
        "actions": np.where(waits, MOVES.index("noop"), actions),
        "returns": returns,
        "live": live,
        "weight": jump_weights(states),
    }


def jr_screen_rows(
    states: list[dict[str, int]], held: list[str], gamma: float, mode: str
) -> dict[str, np.ndarray]:
    screen = JR_SCREENS[mode]
    view = screen.view()
    seen = np.stack([view.observe(s, h) for s, h in zip(states[:-1], held, strict=True)])
    live = np.array([screen.in_play(s) for s in states[:-1]])
    total, returns = 0.0, np.zeros(len(seen), dtype=np.float32)
    for i in reversed(np.flatnonzero(live)):
        reward, over = screen.reward(states[i], states[i + 1])
        total = reward + (0.0 if over else gamma * total)
        returns[i] = total
    jumping = np.array([s["junior_jumping"] > 0 for s in states[:-1]])
    weight = np.where(jumping, JUMPING_WEIGHT, 1.0).astype(np.float32)
    return {mode: seen, "returns": returns, "live": live, "weight": weight}


def frogger_view_rows(
    states: list[dict[str, int]], held: list[str], mode: str
) -> dict[str, np.ndarray]:
    view = FROGGER_VIEWS[mode]()
    seen = np.stack([view.observe(s, h) for s, h in zip(states[:-1], held, strict=True)])
    # The view is zeros while no frog is in play.
    return {mode: seen, "live": seen.any(1)}


def judged_by_sight(scores: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """The planner's scores less what each hop risks as far as a player can see.

    The planner has watched which way the balls will turn, so what it calls safe may be luck.
    It does not score a hop that kills by what it watched, or that it did not look into: such a
    hop counts as somewhat worse than its worst.
    """
    hops = seen[:, QBERT_HOPS].any(2)
    there = np.concatenate([np.ones((len(seen), 1), dtype=bool), hops], axis=1)
    worst = np.where(np.isfinite(scores), scores, np.inf).min(1, keepdims=True)
    worst = np.where(there & np.isfinite(worst), worst - UNSCORED, np.nan)
    risk = 1 - seen[:, QBERT_LIVES_ON]
    return (np.where(np.isfinite(scores), scores, worst) - LIFE * risk).astype(np.float32)


def qbert_view_rows(states: list[dict[str, int]], scores: np.ndarray) -> dict[str, np.ndarray]:
    view = QbertView()
    seen = np.stack([view.observe(s) for s in states[:-1]])
    level = np.array([s["level"] for s in states[:-1]])
    rounds = np.bincount(level)
    return {
        "qbert": seen,
        "scores": judged_by_sight(scores, seen),
        # Without a score he cannot act, or the planner knew no way out.
        "live": np.isfinite(scores).any(1),
        "weight": np.minimum(1.0, QBERT_ROUND / rounds[level]).astype(np.float32),
    }


def load_game_rows(
    folder: Path,
    game,
    gamma: float,
    *,
    rivet_screen: bool,
    barrel_view: str,
    frogger_view: str,
    elevator_screen: bool,
    conveyor_screen: bool,
    jr_screen: str | None,
) -> dict[str, np.ndarray]:
    rows = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
    keys = rows["keys"].tolist()
    states = [dict(zip(keys, s, strict=True)) for s in rows["states"].tolist()]
    level = (
        np.asarray(rows["levels"], dtype=np.int64)
        if "levels" in rows
        else np.array([s["level"] for s in states[:-1]])
    )
    rows.setdefault("scores", np.full((len(level), len(game.actions)), np.nan, np.float32))
    rows["whole"] = np.full(len(level), "learn" not in rows)
    rows.setdefault("learn", np.ones(len(level), dtype=bool))
    if rivet_screen:
        if "held" not in rows:
            raise SystemExit(f"{folder} was recorded without the held actions the rivet view needs")
        return {**rows, **rivet_screen_rows(states, rows["held"], gamma), "level": level}
    if elevator_screen:
        if "held" not in rows:
            raise SystemExit(
                f"{folder} was recorded without the held actions the elevator view needs"
            )
        return {**rows, **elevator_screen_rows(states, rows["held"], gamma), "level": level}
    if conveyor_screen:
        seen = conveyor_screen_rows(states, rows["actions"], rows["held"], gamma)
        return {**rows, **seen, "level": level}
    if jr_screen:
        names = game.action_names()
        seen = jr_screen_rows(states, [names[a] for a in rows["held"]], gamma, jr_screen)
        return {**rows, **seen, "level": level}
    if "mario_x" in keys and "frames" not in rows:
        if barrel_view != "dkong" and "held" not in rows:
            raise SystemExit(f"{folder} was recorded without the held actions {barrel_view} needs")
        # A saved dkong.npy holds an old view.
        rows.pop("dkong", None)
        seen = barrel_screen_rows(states, rows.get("held"), gamma, barrel_view)
        return {**rows, **seen, "level": level}
    total, returns = 0.0, np.zeros(len(states) - 1, dtype=np.float32)
    for i in range(len(returns) - 1, -1, -1):
        total = compute_reward(states[i], states[i + 1], game.reward) + gamma * total
        returns[i] = total
    if "frog_x" in keys and "frames" not in rows:
        names = game.action_names()
        view_rows = frogger_view_rows(states, [names[a] for a in rows["held"]], frogger_view)
        return {**rows, **view_rows, "returns": returns, "level": level}
    if "qbert_row" in keys and "frames" not in rows:
        view_rows = qbert_view_rows(states, rows["scores"])
        return {**rows, **view_rows, "returns": returns, "level": level}
    if "live" in rows:
        live = np.asarray(rows["live"], dtype=bool)
    elif "level_substate" in states[0]:
        live = np.array([s["level_substate"] == 3 and not s["death_flag"] for s in states[:-1]])
    elif "mode" in states[0] and "step" in states[0]:
        live = np.array(
            [
                s["mode"] == 3 and s["step"] == 0x0C and s.get("mario_alive", 1) == 1
                for s in states[:-1]
            ]
        )
    else:
        live = np.ones(len(states) - 1, dtype=bool)
    return {**rows, "returns": returns, "live": live, "level": level}


def action_targets(actions: torch.Tensor, scores: torch.Tensor, temperature: float) -> torch.Tensor:
    """Probabilities to copy: shared by score where the planner scored the moves, else the action.

    Moves without a score are closed, so they get none.
    """
    chosen = nn.functional.one_hot(actions, scores.shape[1]).float()
    scored = scores.isfinite()
    shared = (scores.where(scored, -torch.inf) / temperature).softmax(1)
    return torch.where(scored.any(1, keepdim=True), shared, chosen)


def batch_parts(shares: list[float], batch: int) -> list[int]:
    """How many rows of a batch come from each part, adding up to `batch`."""
    edges = np.round(np.cumsum([0.0, *shares]) / sum(shares) * batch).astype(int)
    return np.diff(edges).tolist()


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
    parser.add_argument("--examples", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--shares",
        type=float,
        nargs="+",
        help="part of each batch drawn from each --examples folder (default: by their rows)",
    )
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
        "--score-temperature",
        type=float,
        help="score gap that makes a move e times less likely to be copied: default "
        f"{SCORE_TEMPERATURE['maze']} dots for Pac-Man, a chance of {SCORE_TEMPERATURE['frogger']} "
        f"to get home for Frogger, {SCORE_TEMPERATURE['qbert']} for Q*bert (a cube is worth 10)",
    )
    parser.add_argument(
        "--scored-only", action="store_true", help="train only on steps the planner scored"
    )
    screen = parser.add_mutually_exclusive_group()
    screen.add_argument(
        "--rivet-screen",
        action="store_true",
        help="Donkey Kong: train on the rivet screen instead of the barrels",
    )
    screen.add_argument(
        "--elevator-screen",
        action="store_true",
        help="Donkey Kong: train on the elevator screen instead of the barrels",
    )
    screen.add_argument(
        "--conveyor-screen",
        action="store_true",
        help="Donkey Kong: train on the conveyor screen instead of the barrels",
    )
    screen.add_argument(
        "--jr-screen",
        choices=list(JR_SCREENS),
        help="Donkey Kong Jr.: view of the screen to train on",
    )
    parser.add_argument(
        "--barrel-view",
        choices=list(BARREL_VIEWS),
        default="dkong",
        help="Donkey Kong: view of the barrel screen to train on",
    )
    parser.add_argument(
        "--frogger-view",
        choices=list(FROGGER_VIEWS),
        default="frogger",
        help="Frogger: view to train on",
    )
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    device = auto_device()
    torch.manual_seed(args.seed)
    game = resolve_game(args.game)

    if args.shares and len(args.shares) != len(args.examples):
        raise SystemExit("--shares needs one number for each --examples folder")
    found = sorted(
        (p.parent, i) for i, r in enumerate(args.examples) for p in r.glob("*/actions.npy")
    )
    folders = [f for f, _ in found]
    missing = set(args.holdout) - {f.name for f in folders}
    if missing:
        raise SystemExit(f"no such game: {sorted(missing)}")
    games = [
        load_game_rows(
            f,
            game,
            args.gamma,
            rivet_screen=args.rivet_screen,
            barrel_view=args.barrel_view,
            frogger_view=args.frogger_view,
            elevator_screen=args.elevator_screen,
            conveyor_screen=args.conveyor_screen,
            jr_screen=args.jr_screen,
        )
        for f in folders
    ]
    held_out = [f.name in args.holdout for f in folders]
    test = np.concatenate(
        [np.full(len(g["live"]), out) for g, out in zip(games, held_out, strict=True)]
    )
    first = np.concatenate(
        [np.full(len(g["live"]), start) for g, start in zip(games, _starts(games), strict=True)]
    )
    # A saved dkong.npy holds an old view, so the other screens come first.
    screens = ("rivets", "elevators", "conveyors", *JR_SCREENS)
    kinds = (
        "maze_turns_fake",
        "maze_turns_plus",
        "maze_turns_actions_history",
        "maze_turns_actions",
        "maze_turns",
        "maze_ahead",
        "maze",
        *screens,
        *BARREL_VIEWS,
        *FROGGER_VIEWS,
        "qbert",
    )
    feature_kind = next((k for k in kinds if k in games[0]), None)
    if any(next((k for k in kinds if k in g), None) != feature_kind for g in games):
        raise SystemExit(
            f"examples mix {feature_kind}-view games and frame games: train on one kind"
        )
    copies = feature_kind in (*screens, *BARREL_VIEWS)
    columns = ("actions", "scores", "returns", "live", "level", "learn", "whole")
    weighted = "weight" in games[0]
    columns += ("weight",) if weighted else ()
    obs_keys = (feature_kind,) if feature_kind else ("frames", "ram")
    data = {
        name: torch.from_numpy(np.concatenate([g[name] for g in games])).to(device)
        for name in (*columns, *obs_keys)
    }
    test, first = torch.from_numpy(test).to(device), torch.from_numpy(first).to(device)
    if copies:
        data["targets"] = nn.functional.one_hot(data["actions"], len(game.actions)).float()
    else:
        temperature = args.score_temperature or SCORE_TEMPERATURE.get(feature_kind, 4.0)
        data["targets"] = action_targets(data["actions"], data["scores"], temperature)
    scored = data["scores"].isfinite().any(1)
    use = data["live"] & data["learn"] & (scored | (not args.scored_only))
    train_rows = torch.nonzero(use & ~test).squeeze(1)
    test_rows = torch.nonzero(data["live"] & data["learn"] & test).squeeze(1)
    if not len(train_rows):
        raise SystemExit("no steps to train on: --scored-only needs games from plan_games.py")
    print(f"{len(folders)} games, {len(train_rows)} training steps, {len(test_rows)} test steps")
    pools, parts = [train_rows], [args.batch]
    if args.shares:
        part = np.concatenate(
            [np.full(len(g["live"]), i) for g, (_, i) in zip(games, found, strict=True)]
        )
        part = torch.from_numpy(part).to(device)[train_rows]
        pools = [train_rows[part == i] for i in range(len(args.examples))]
        parts = batch_parts(args.shares, args.batch)
        for folder, pool in zip(args.examples, pools, strict=True):
            if not len(pool):
                raise SystemExit(f"no steps to train on in {folder}")

    meta = {
        "game": args.game,
        "obs_mode": feature_kind or "pixels+ram",
        **view_timing(feature_kind or "pixels+ram"),
        "stack_frames": STACK,
        "obs_size": [84, 84] if feature_kind else list(data["frames"].shape[1:]),
        "downscale": "area" if feature_kind else examples_downscale(games),
        "ram_dim": 0 if feature_kind else data["ram"].shape[1],
        "n_actions": len(game.actions),
    }
    meta["obs_shape"] = (
        [data[feature_kind].shape[1]] if feature_kind else [STACK, *meta["obs_size"]]
    )
    model = ActorCritic(_space_from_meta(meta), meta["n_actions"]).to(device)
    if args.resume:
        start, start_meta = load_checkpoint(str(args.resume), device=device)
        weights = start.state_dict()
        prefix_widen = (
            start_meta.get("obs_mode") != meta["obs_mode"]
            and maze_view_extends(start_meta.get("obs_mode"), meta["obs_mode"])
            and isinstance(start_meta.get("obs_shape"), (list, tuple))
            and len(start_meta["obs_shape"]) == len(meta["obs_shape"]) == 1
            and 0 < int(start_meta["obs_shape"][0]) < int(meta["obs_shape"][0])
        )
        if (
            widens_to(start_meta, meta["obs_mode"])
            or prefix_widen
            or (
                start_meta["obs_mode"] == meta["obs_mode"] == "elevators"
                and start_meta["obs_shape"][0] in elevator_feature_counts()
            )
        ):
            weights = widen_inputs(weights, meta["obs_shape"][0])
            start_meta |= {key: meta[key] for key in ("obs_mode", "obs_shape")}
        for key in ("obs_mode", "obs_shape", "downscale", "frame_skip", "until_ready"):
            if start_meta[key] != meta[key]:
                raise SystemExit(f"checkpoint has {key}={start_meta[key]}, examples {meta[key]}")
        model.load_state_dict(weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, eps=1e-5, weight_decay=args.weight_decay
    )

    def batch(rows: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        if feature_kind:
            return data[feature_kind][rows]
        return {"pixels": data["frames"][stack_index(rows, first)], "ram": data["ram"][rows]}

    def policy_loss(logits: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        targets = data["targets"][rows]
        if not weighted:
            return nn.functional.cross_entropy(logits, targets)
        weight = data["weight"][rows]
        losses = nn.functional.cross_entropy(logits, targets, reduction="none")
        return (losses * weight).sum() / weight.sum()

    best_loss = {"actor": np.inf, "critic": np.inf}
    best_weights: dict[str, dict] = {}

    def keep_best(update: int) -> None:
        with torch.no_grad():
            logits = torch.cat([model.actor(batch(rows)) for rows in test_rows.split(4096)])
            whole = test_rows[data["whole"][test_rows]]
            values = torch.cat([model.get_value(batch(rows)) for rows in whole.split(4096)])
        losses = {
            "actor": policy_loss(logits, test_rows).item(),
            "critic": ((values - data["returns"][whole]) ** 2).mean().item(),
        }
        for part, loss in losses.items():
            if loss < best_loss[part]:
                best_loss[part] = loss
                best_weights[part] = copy.deepcopy(getattr(model, part).state_dict())
                print(f"update {update}: best {part} so far, held-out loss {loss:.4f}")

    def report(update: int) -> None:
        with torch.no_grad():
            logits = torch.cat([model.actor(batch(rows)) for rows in test_rows.split(4096)])
        picked = logits.argmax(1)
        right = picked == data["actions"][test_rows]
        one = data["level"][test_rows] + game.level_offset == 1
        worth = data["scores"][test_rows]
        lost = worth.nan_to_num(-torch.inf).amax(1) - worth.gather(1, picked[:, None]).squeeze(1)
        lost = lost[lost.isfinite()]
        print(
            json.dumps(
                {
                    "update": update,
                    "test_accuracy": round(right.float().mean().item(), 4),
                    "level_1_accuracy": round(right[one].float().mean().item(), 4),
                    "test_loss": round(policy_loss(logits, test_rows).item(), 4),
                    # How much worse the picked move was than the planner's best, in the
                    # planner's units: dots for Pac-Man, pixels on Donkey Kong's barrels, frames on
                    # its rivets, the chance to get home for Frogger, a tenth of a cube for Q*bert.
                    "score_lost": round(lost.mean().item(), 5) if len(lost) else None,
                }
            ),
            flush=True,
        )

    common = torch.bincount(data["actions"][train_rows]).argmax()
    print("always the commonest action:", (data["actions"][test_rows] == common).float().mean())
    keeps_best = copies or feature_kind in (*FROGGER_VIEWS, "qbert")
    if keeps_best:
        keep_best(0)
    for update in range(1, args.updates + 1):
        optimizer.param_groups[0]["lr"] = args.learning_rate * (1 - (update - 1) / args.updates)
        rows = torch.cat(
            [
                pool[torch.randint(len(pool), (n,), device=device)]
                for pool, n in zip(pools, parts, strict=True)
            ]
        )
        obs = batch(rows)
        actor_loss = policy_loss(model.actor(obs), rows)
        whole = data["whole"][rows]
        errors = (model.get_value(obs) - data["returns"][rows]) ** 2
        value_loss = 0.5 * (errors * whole).sum() / whole.sum().clamp_min(1)
        optimizer.zero_grad()
        (actor_loss + 0.5 * value_loss).backward()
        nn.utils.clip_grad_norm_(model.actor.parameters(), 0.5)
        nn.utils.clip_grad_norm_(model.critic.parameters(), 0.5)
        optimizer.step()
        if update % max(1, args.updates // 10) == 0:
            report(update)
        if keeps_best and update % max(1, args.updates // 20) == 0:
            keep_best(update)
    for part, weights in best_weights.items():
        getattr(model, part).load_state_dict(weights)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(str(args.out), model, PPOConfig(gamma=args.gamma, seed=args.seed), meta=meta)
    print(f"saved {args.out}")


def _starts(games: list[dict[str, np.ndarray]]) -> list[int]:
    return np.cumsum([0] + [len(g["live"]) for g in games[:-1]]).tolist()


if __name__ == "__main__":
    main()
