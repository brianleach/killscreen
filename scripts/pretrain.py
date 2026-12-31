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
from killscreen.pacman_turns_buffer import (
    ABLATION_MODES,
    ablate_action_hidden_rows,
    grid_feature_count,
    grid_shape,
    turns_actions_history_buffer_feature_count,
)
from killscreen.ppo import (
    ActorCritic,
    HybridActorCritic,
    PPOConfig,
    ResidualActorCritic,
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
# Hard-example weighting defaults for planner-guided Pac-Man rows.
HARD_GAP = 20.0
HARD_MARGIN = 5.0
ENDGAME_DOTS = 50
NEAR_DEATH_STEPS = 20
DOOMED_SCORE = -119.0
HARD_BOOST = 4.0
ENDGAME_BOOST = 2.0
NEAR_DEATH_BOOST = 4.0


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
    states: list[dict[str, int]],
    held: list[str],
    gamma: float,
    mode: str,
    seen: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    screen = JR_SCREENS[mode]
    if seen is None:
        view = screen.view()
        seen = np.stack([view.observe(s, h) for s, h in zip(states[:-1], held, strict=True)])
    else:
        seen = np.asarray(seen, dtype=np.float32)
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
    buffer_ablation: str | None = None,
) -> dict[str, np.ndarray]:
    rows = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
    keys = rows["keys"].tolist()
    states = [dict(zip(keys, s, strict=True)) for s in rows["states"].tolist()]
    level = (
        np.asarray(rows["levels"], dtype=np.int64)
        if "levels" in rows
        else np.array([s["level"] for s in states[:-1]])
    )
    if (
        "maze_turns_actions_history_buffer_level" not in rows
        and "maze_turns_actions_history_buffer" in rows
    ):
        base = np.asarray(rows["maze_turns_actions_history_buffer"], dtype=np.float32)
        extra = np.zeros((len(base), 22), dtype=np.float32)
        playing = np.array(
            [
                s["level_substate"] == 3 and not s["death_flag"] and s["dots_remaining"] > 0
                for s in states[:-1]
            ]
        )
        if playing.any():
            at = np.flatnonzero(playing)
            levels = np.array([s["level"] for s in states[:-1]], dtype=np.int64)
            dots = np.array([s["dots_remaining"] for s in states[:-1]], dtype=np.float32)
            extra[at, np.clip(levels[at], 0, 20)] = 1.0
            extra[at, 21] = np.clip(dots[at], 0, 244) / 244.0
        rows["maze_turns_actions_history_buffer_level"] = np.concatenate([base, extra], axis=1)
    if (
        "maze_turns_actions_history_buffer" not in rows
        and "maze_turns_actions_history_buffer_grid" in rows
    ):
        width = turns_actions_history_buffer_feature_count(game)
        rows["maze_turns_actions_history_buffer"] = np.asarray(
            rows["maze_turns_actions_history_buffer_grid"]
        )[:, :width]
    if buffer_ablation is not None and "maze_turns_actions_history_buffer" in rows:
        key = f"maze_turns_actions_history_buffer_{buffer_ablation}"
        if key not in rows:
            rows[key] = ablate_action_hidden_rows(
                rows["maze_turns_actions_history_buffer"], game, buffer_ablation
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
        saved = rows.get(jr_screen)
        if saved is not None and len(saved) != len(states) - 1:
            saved = None
        seen = jr_screen_rows(states, [names[a] for a in rows["held"]], gamma, jr_screen, saved)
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


def _state_columns(states, keys: list[str] | np.ndarray | None = None) -> dict[str, np.ndarray]:
    """State fields as arrays from state dicts, a column dict, or a state array plus keys."""
    if states is None:
        return {}
    if isinstance(states, dict):
        return {str(name): np.asarray(values) for name, values in states.items()}
    if isinstance(states, np.ndarray):
        if keys is None:
            raise ValueError("a states array needs keys")
        names = [str(key) for key in keys]
        table = np.asarray(states)
        if table.ndim != 2 or table.shape[1] != len(names):
            raise ValueError(f"states shape {table.shape} does not match {len(names)} keys")
        return {name: table[:, i] for i, name in enumerate(names)}
    states = list(states)
    if not states:
        return {}
    names = [str(key) for key in states[0]]
    return {name: np.asarray([state[name] for state in states]) for name in names}


def hard_row_weights(
    scores: np.ndarray,
    actions: np.ndarray,
    policy_actions: np.ndarray | None = None,
    states=None,
    live: np.ndarray | None = None,
    *,
    keys: list[str] | np.ndarray | None = None,
    hard_gap: float = HARD_GAP,
    hard_margin: float = HARD_MARGIN,
    endgame_dots: int = ENDGAME_DOTS,
    near_death_steps: int = NEAR_DEATH_STEPS,
    doomed_score: float = DOOMED_SCORE,
    hard_boost: float = HARD_BOOST,
    endgame_boost: float = ENDGAME_BOOST,
    near_death_boost: float = NEAR_DEATH_BOOST,
    doomed_weight: float = 0.0,
) -> dict[str, np.ndarray]:
    """Per-row weights and masks for hard planner-guided rows.

    Doomed rows (all finite teacher scores <= doomed_score) get `doomed_weight`, which is 0
    by default so they are dropped. Hard rows are live rows with a positive teacher top
    score where the policy's action is worse than the teacher's top score by more than
    `hard_gap`, or where the teacher's top score beats the next best by less than
    `hard_margin`. Endgame rows have at most `endgame_dots` dots left; near-death rows are
    within `near_death_steps` live rows before a lost life. Boosts multiply the weight.
    """
    scores = np.asarray(scores, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.int64)
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2-D, got shape {scores.shape}")
    rows = len(actions)
    if len(scores) != rows:
        raise ValueError(f"scores has {len(scores)} rows, actions {rows}")
    if policy_actions is None:
        policy = actions
    else:
        policy = np.asarray(policy_actions, dtype=np.int64)
        if len(policy) != rows:
            raise ValueError(f"policy_actions has {len(policy)} rows, actions {rows}")
    columns = _state_columns(states, keys)
    if live is None:
        if "level_substate" in columns and "death_flag" in columns:
            live = (columns["level_substate"][:rows] == 3) & (columns["death_flag"][:rows] == 0)
        else:
            live = np.ones(rows, dtype=bool)
    else:
        live = np.asarray(live, dtype=bool)
        if len(live) != rows:
            raise ValueError(f"live has {len(live)} rows, actions {rows}")

    finite = np.isfinite(scores)
    any_finite = finite.any(1)
    masked = np.where(finite, scores, -np.inf)
    top = masked.max(1)
    if scores.shape[1] > 1:
        second = np.partition(masked, -2, axis=1)[:, -2]
    else:
        second = np.full(rows, -np.inf, dtype=np.float32)
    margin = np.where(np.isfinite(second), top - second, np.inf)
    policy_score = scores[np.arange(rows), policy]
    gap = np.where(np.isfinite(policy_score), top - policy_score, np.inf)
    doomed = live & any_finite & (top <= doomed_score)
    positive = live & ~doomed & any_finite & (top > 0)
    hard = positive & ((gap > hard_gap) | (margin < hard_margin))

    endgame = np.zeros(rows, dtype=bool)
    if "dots_remaining" in columns:
        dots = np.asarray(columns["dots_remaining"][:rows])
        endgame = positive & (dots <= endgame_dots)

    near_death = np.zeros(rows, dtype=bool)
    if "lives" in columns and near_death_steps > 0:
        lives = np.asarray(columns["lives"])
        for drop in np.flatnonzero(lives[1:] < lives[:-1]):
            j = min(int(drop), rows - 1)
            seen = 0
            while j >= 0 and seen < near_death_steps:
                if live[j]:
                    near_death[j] = True
                    seen += 1
                j -= 1
        near_death &= positive

    weight = np.zeros(rows, dtype=np.float32)
    weight[live] = 1.0
    if doomed_weight > 0:
        weight[doomed] = np.float32(doomed_weight)
    else:
        weight[doomed] = 0.0
    weight[hard] *= np.float32(hard_boost)
    weight[endgame] *= np.float32(endgame_boost)
    weight[near_death] *= np.float32(near_death_boost)
    return {
        "weight": weight,
        "live": live,
        "doomed": doomed,
        "hard": hard,
        "endgame": endgame,
        "near_death": near_death,
        "top": top,
        "margin": margin,
        "gap": gap,
    }


def sample_batch(
    pools: list[torch.Tensor],
    parts: list[int],
    *,
    hard_pool: torch.Tensor | None = None,
    hard_share: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw a batch from the pools, with `hard_share` of rows from the hard pool."""
    total = sum(parts)
    n_hard = int(total * hard_share + 0.5) if hard_pool is not None and hard_share > 0 else 0
    pieces = []
    if n_hard:
        rows = torch.randint(
            len(hard_pool), (n_hard,), generator=generator, device=hard_pool.device
        )
        pieces.append(hard_pool[rows])
    rest = total - n_hard
    if rest:
        rest_parts = parts if n_hard == 0 else batch_parts([float(p) for p in parts], rest)
        for pool, n in zip(pools, rest_parts, strict=True):
            if n:
                rows = torch.randint(len(pool), (n,), generator=generator, device=pool.device)
                pieces.append(pool[rows])
    return torch.cat(pieces)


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
    parser.add_argument(
        "--hard-share",
        type=float,
        default=0.0,
        help="share of each batch drawn from hard rows (0 keeps old behavior)",
    )
    parser.add_argument(
        "--hard-gap",
        type=float,
        default=HARD_GAP,
        help="hard row when the policy's move scores this much below the teacher's best",
    )
    parser.add_argument(
        "--hard-margin",
        type=float,
        default=HARD_MARGIN,
        help="hard row when the teacher's best beats the next best by less than this",
    )
    parser.add_argument(
        "--endgame-dots",
        type=int,
        default=ENDGAME_DOTS,
        help="boost rows with this many dots left or fewer",
    )
    parser.add_argument(
        "--near-death-steps",
        type=int,
        default=NEAR_DEATH_STEPS,
        help="boost rows within this many live steps before a lost life",
    )
    parser.add_argument(
        "--doomed-score",
        type=float,
        default=DOOMED_SCORE,
        help="doomed rows have all finite teacher scores at or below this",
    )
    parser.add_argument(
        "--doomed-weight",
        type=float,
        default=0.0,
        help="weight for doomed rows (0 drops them)",
    )
    parser.add_argument(
        "--hard-boost",
        type=float,
        default=HARD_BOOST,
        help="weight multiplier for hard rows",
    )
    parser.add_argument(
        "--endgame-boost",
        type=float,
        default=ENDGAME_BOOST,
        help="weight multiplier for endgame rows",
    )
    parser.add_argument(
        "--near-death-boost",
        type=float,
        default=NEAR_DEATH_BOOST,
        help="weight multiplier for near-death rows",
    )
    parser.add_argument(
        "--kl-coef",
        type=float,
        default=0.0,
        help="KL anchor to the --resume policy (0 disables it)",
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
    parser.add_argument(
        "--buffer-ablation",
        choices=ABLATION_MODES,
        help="derive an ablated 300-value buffer view with the MAME-missing fields removed",
    )
    parser.add_argument(
        "--feature-kind",
        help="observation key to train on when several are present or derived",
    )
    parser.add_argument(
        "--encoder",
        choices=("mlp", "residual", "hybrid"),
        default="mlp",
        help="vector-view encoder: two-layer MLP, residual MLP or vector plus spatial grid",
    )
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not 0.0 <= args.hard_share <= 1.0:
        raise SystemExit("--hard-share must be in [0, 1]")
    if args.kl_coef < 0:
        raise SystemExit("--kl-coef must be non-negative")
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
            buffer_ablation=args.buffer_ablation,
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
        "maze_turns_actions_history_buffer_grid",
        "maze_turns_actions_history_buffer_mame",
        "maze_turns_actions_history_buffer_zero",
        "maze_turns_actions_history_buffer_level",
        "maze_turns_actions_history_buffer",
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
    if args.feature_kind is not None:
        feature_kind = args.feature_kind
        if feature_kind not in kinds:
            raise SystemExit(f"unknown --feature-kind {feature_kind!r}")
        if any(feature_kind not in g for g in games):
            raise SystemExit(f"not every example has {feature_kind}")
    else:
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
    meta = {
        "game": args.game,
        "obs_mode": feature_kind or "pixels+ram",
        "encoder": args.encoder,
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
    if args.encoder == "hybrid":
        if feature_kind != "maze_turns_actions_history_buffer_grid":
            raise SystemExit("--encoder hybrid needs maze_turns_actions_history_buffer_grid rows")
        spatial_shape = list(grid_shape(game))
        vector_dim = int(data[feature_kind].shape[1]) - grid_feature_count(game)
        meta["vector_dim"] = vector_dim
        meta["spatial_shape"] = spatial_shape
        model = HybridActorCritic(
            _space_from_meta(meta),
            meta["n_actions"],
            vector_dim=vector_dim,
            spatial_shape=tuple(spatial_shape),
        ).to(device)
    else:
        model_class = ResidualActorCritic if args.encoder == "residual" else ActorCritic
        model = model_class(_space_from_meta(meta), meta["n_actions"]).to(device)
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
        if start_meta.get("encoder", "mlp") != meta["encoder"]:
            raise SystemExit(
                f"checkpoint has encoder={start_meta.get('encoder', 'mlp')}, "
                f"examples {meta['encoder']}"
            )
        model.load_state_dict(weights)
    base_model = None
    if args.kl_coef > 0:
        if not args.resume:
            raise SystemExit("--kl-coef needs --resume")
        base_model = copy.deepcopy(model)
        base_model.eval()
        for param in base_model.parameters():
            param.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, eps=1e-5, weight_decay=args.weight_decay
    )

    def batch(rows: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        if feature_kind:
            return data[feature_kind][rows]
        return {"pixels": data["frames"][stack_index(rows, first)], "ram": data["ram"][rows]}

    scored = data["scores"].isfinite().any(1)
    use = data["live"] & data["learn"] & (scored | (not args.scored_only))
    hard_on = args.hard_share > 0
    hard_pool = None
    hard_tensor = None
    sampler = None
    hard_stats: dict[str, float] = {}
    keep = None
    if hard_on:
        has_weight = weighted
        policy_actions = np.empty(len(data["live"]), dtype=np.int64)
        with torch.no_grad():
            for begin in range(0, len(policy_actions), 4096):
                end = min(begin + 4096, len(policy_actions))
                rows = torch.arange(begin, end, device=device)
                policy_actions[begin:end] = model.actor(batch(rows)).argmax(1).cpu().numpy()
        offsets = _starts(games)
        weight_parts, mask_parts = [], {k: [] for k in ("hard", "doomed", "endgame", "near_death")}
        for g, offset in zip(games, offsets, strict=True):
            n = len(g["live"])
            part = hard_row_weights(
                g["scores"],
                g["actions"],
                policy_actions[offset : offset + n],
                g["states"],
                g["live"],
                keys=g["keys"],
                hard_gap=args.hard_gap,
                hard_margin=args.hard_margin,
                endgame_dots=args.endgame_dots,
                near_death_steps=args.near_death_steps,
                doomed_score=args.doomed_score,
                hard_boost=args.hard_boost,
                endgame_boost=args.endgame_boost,
                near_death_boost=args.near_death_boost,
                doomed_weight=args.doomed_weight,
            )
            weight_parts.append(part["weight"])
            for name in mask_parts:
                mask_parts[name].append(part[name])
        weight_np = np.concatenate(weight_parts)
        weight_tensor = torch.from_numpy(weight_np).to(device)
        data["weight"] = data["weight"] * weight_tensor if has_weight else weight_tensor
        weighted = True
        hard_np = np.concatenate(mask_parts["hard"])
        doomed_np = np.concatenate(mask_parts["doomed"])
        endgame_np = np.concatenate(mask_parts["endgame"])
        near_np = np.concatenate(mask_parts["near_death"])
        hard_tensor = torch.from_numpy(hard_np).to(device)
        keep_np = (~doomed_np) if args.doomed_weight <= 0 else np.ones(len(doomed_np), bool)
        keep = torch.from_numpy(keep_np).to(device)
        base_train = torch.nonzero(use & ~test).squeeze(1).cpu().numpy()
        hard_stats = {
            "hard": int(hard_np[base_train].sum()),
            "doomed": int(doomed_np[base_train].sum()),
            "endgame": int(endgame_np[base_train].sum()),
            "near_death": int(near_np[base_train].sum()),
        }
        sampler = torch.Generator(device=device)
        sampler.manual_seed(args.seed)
    train_use = use if keep is None else use & keep
    train_rows = torch.nonzero(train_use & ~test).squeeze(1)
    test_use = data["live"] & data["learn"] & test
    if keep is not None:
        test_use = test_use & keep
    test_rows = torch.nonzero(test_use).squeeze(1)
    if not len(train_rows):
        raise SystemExit("no steps to train on: --scored-only needs games from plan_games.py")
    print(f"{len(folders)} games, {len(train_rows)} training steps, {len(test_rows)} test steps")
    if hard_on:
        if hard_tensor is not None:
            hard_pool = train_rows[hard_tensor[train_rows]]
        if args.hard_share > 0 and (hard_pool is None or not len(hard_pool)):
            raise SystemExit("no hard rows to sample with --hard-share")
        print(
            f"hard weighting: hard rows {hard_stats['hard']} "
            f"({hard_stats['hard'] / max(1, len(train_rows)):.4f} of training), "
            f"doomed rows dropped {hard_stats['doomed'] if args.doomed_weight <= 0 else 0}, "
            f"doomed rows down-weighted "
            f"{hard_stats['doomed'] if args.doomed_weight > 0 else 0}, "
            f"endgame rows {hard_stats['endgame']}, "
            f"near-death rows {hard_stats['near_death']}, hard share {args.hard_share:.3f}"
        )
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
        record = {
            "update": update,
            "test_accuracy": round(right.float().mean().item(), 4),
            "level_1_accuracy": round(right[one].float().mean().item(), 4),
            "test_loss": round(policy_loss(logits, test_rows).item(), 4),
            # How much worse the picked move was than the planner's best, in the
            # planner's units: dots for Pac-Man, pixels on Donkey Kong's barrels, frames on
            # its rivets, the chance to get home for Frogger, a tenth of a cube for Q*bert.
            "score_lost": round(lost.mean().item(), 5) if len(lost) else None,
        }
        if hard_on:
            record["hard_share"] = round(hard_stats["hard"] / max(1, len(train_rows)), 4)
        print(json.dumps(record), flush=True)

    common = torch.bincount(data["actions"][train_rows]).argmax()
    print("always the commonest action:", (data["actions"][test_rows] == common).float().mean())
    keeps_best = copies or feature_kind in (*FROGGER_VIEWS, "qbert")
    if keeps_best:
        keep_best(0)
    for update in range(1, args.updates + 1):
        optimizer.param_groups[0]["lr"] = args.learning_rate * (1 - (update - 1) / args.updates)
        rows = sample_batch(
            pools,
            parts,
            hard_pool=hard_pool,
            hard_share=args.hard_share if hard_on else 0.0,
            generator=sampler,
        )
        obs = batch(rows)
        logits = model.actor(obs)
        actor_loss = policy_loss(logits, rows)
        if base_model is not None:
            with torch.no_grad():
                base_probs = base_model.actor(obs).softmax(1)
            kl = nn.functional.kl_div(logits.log_softmax(1), base_probs, reduction="batchmean")
            actor_loss = actor_loss + args.kl_coef * kl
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
