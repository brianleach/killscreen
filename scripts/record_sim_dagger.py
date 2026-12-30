"""Record simulator games with planner labels for DAgger / correction training.

A checkpoint policy can play a share of the turns while the planner labels every live
step.  The saved action is always the planner's label; `scores` holds the planner's
scores, and `policy_played` marks steps where the policy chose the action that was
sent to the env.  Use `--planner rust` for the early-turn planner and `--obs-mode`
to choose the maze view saved as `<obs_mode>.npy`.  A policy trained on a shorter
prefix view can play from the first values of a wider view.  Board and route paths
are runtime arguments; output stays under gitignored data/.

Usage:
  python scripts/record_sim_dagger.py --board data/sim/board_l21.json \
      --route-dir data/plans/routes_frames_plus/L21 \
      --seeds 734000-734063 --planner rust --obs-mode maze_turns_actions \
      --policy checkpoints/pac21_sticky_best.pt \
      --policy-share 0.8 --out data/plans/pac21_sim_dagger

With --chain the game continues across levels with SimChainEnv, routes switch per
displayed level (--route-root for L1..L20, --route-dir for L21 and above), and rows
also save `levels.npy` and `live.npy` alongside the states and action-history view.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

STATE_KEYS = [
    "level",
    "level_substate",
    "death_flag",
    "dots_eaten",
    "dots_remaining",
    "ghosts_eaten",
    "lives",
    "score",
]


def load_random_directions(path: str | Path | None) -> np.ndarray | None:
    if path is None:
        return None
    return np.asarray(np.load(path)).reshape(-1)


def policy_obs_width(path: str | Path, meta: dict, obs_mode: str, obs_dim: int) -> int:
    """How many values of the env observation the checkpoint reads."""
    from killscreen.env import maze_view_extends

    mode = meta.get("obs_mode")
    shape = meta.get("obs_shape")
    if not (isinstance(shape, (list, tuple)) and len(shape) == 1):
        raise ValueError(f"{path} plays from obs_shape={shape}, not a vector view")
    width = int(shape[0])
    if mode == obs_mode:
        if width != obs_dim:
            raise ValueError(f"{path} plays from {mode} with shape {shape}, not {obs_dim}")
        return width
    if not (0 < width < obs_dim and maze_view_extends(mode, obs_mode)):
        raise ValueError(f"{path} plays from {mode} with shape {shape}, not {obs_mode} [{obs_dim}]")
    return width


def record(
    seed: int,
    *,
    board: str,
    route_dir: str | None,
    out: str,
    policy: str | None,
    policy_share: float,
    paths: int,
    retries: int,
    tiles: int,
    steps: int,
    replan: int,
    route_candidates: int,
    danger_weight: float,
    sticky: float,
    delay: int,
    max_steps: int,
    random_directions: np.ndarray | list[int] | None = None,
    planner: str = "rust",
    obs_mode: str = "maze_turns",
    chain: bool = False,
    start_level: int | None = None,
    stop_level: int | None = None,
    routes_root: str | Path | None = None,
) -> dict:
    from killscreen.sim_env import SimPacmanEnv

    if planner == "rust":
        from killscreen.sim_planner_rust import RustRoutePlanner as PlannerClass
    else:
        from killscreen.sim_planner import SimRoutePlanner as PlannerClass
    if chain:
        from killscreen.sim_chain_env import SimChainEnv
        from killscreen.sim_fullgame import displayed_level, route_dir_for_level

    level = (1 if chain else 21) if start_level is None else int(start_level)
    inner = SimPacmanEnv(
        board,
        level=level,
        sticky_action_prob=sticky,
        start_delay_max_frames=delay,
        obs_mode=obs_mode,
        random_directions=random_directions,
        end_on_level_clear=False,
    )
    env = SimChainEnv(inner, stop_at_level=stop_level) if chain else inner
    obs_dim = int(env.observation_space.shape[0])
    obs, info = env.reset(seed=seed)
    current_level = displayed_level(info) if chain else int(info["level"])

    def route_for(displayed: int) -> str | None:
        if chain and routes_root is not None:
            return str(route_dir_for_level(displayed, routes_root, route_dir))
        return route_dir

    def make_teacher(route: str | None):
        return PlannerClass(
            inner,
            route,
            board,
            seed=seed,
            paths=paths,
            retries=retries,
            tiles=tiles,
            steps=steps,
            replan=replan,
            sticky=sticky,
            route_candidates=route_candidates,
            danger_weight=danger_weight,
        )

    teacher = make_teacher(route_for(current_level))
    model = None
    policy_width = obs_dim
    if policy is not None:
        import torch

        from killscreen.ppo import greedy_action, load_checkpoint

        torch.set_num_threads(1)
        model, meta = load_checkpoint(policy)
        policy_width = policy_obs_width(policy, meta, obs_mode, obs_dim)
    turns = np.random.default_rng([seed, 1])
    names = inner.game.action_names()
    seen, actions, held, scores, states, played = [], [], [], [], [], []
    live_rows, levels = [], []
    began = time.perf_counter()
    cleared = False
    policy_turns = 0
    route_hits = 0
    for _ in range(max_steps):
        state = env.last_state
        live = state["level_substate"] == 3 and not state["death_flag"]
        if live:
            wanted = teacher.choose(int(inner._last_action))
            worth = teacher.scores or {}
            use_policy = model is not None and turns.random() < policy_share
            if use_policy:
                policy_obs = obs if policy_width == obs_dim else np.asarray(obs)[:policy_width]
                action = int(greedy_action(model, policy_obs))
            else:
                action = int(wanted)
            played.append(int(use_policy))
            policy_turns += int(use_policy)
        else:
            teacher.forget()
            wanted = 0
            worth = {}
            action = 0
            played.append(0)
        seen.append(np.asarray(obs, dtype=np.float32))
        actions.append(int(wanted))
        held.append(int(inner._last_action))
        scores.append([worth.get(name, np.nan) for name in names])
        states.append([int(state[k]) for k in STATE_KEYS])
        live_rows.append(bool(live))
        levels.append(int(state["level"]))
        obs, _, term, trunc, info = env.step(action)
        if chain:
            nxt = displayed_level(info)
            if nxt != current_level:
                cleared = True
                current_level = nxt
                teacher.forget()
                if not (term or trunc):
                    route_hits += teacher.route_hits
                    teacher = make_teacher(route_for(nxt))
        elif int(info["level"]) > current_level:
            cleared = True
            break
        if term or trunc:
            break
    route_hits += teacher.route_hits
    final = env.last_state
    states.append([int(final[k]) for k in STATE_KEYS])
    final_level = displayed_level(info) if chain else int(info.get("level", current_level))
    levels_cleared = int(info.get("levels_cleared", 0)) if chain else int(cleared)
    seconds = time.perf_counter() - began
    env.close()
    folder = Path(out) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    rows = {
        "actions": np.array(actions, dtype=np.int64),
        "scores": np.array(scores, dtype=np.float32),
        "states": np.array(states, dtype=np.int64),
        "keys": np.array(STATE_KEYS),
        "held": np.array(held, dtype=np.int64),
        obs_mode: np.array(seen, dtype=np.float32),
        "policy_played": np.array(played, dtype=np.int8),
        "live": np.array(live_rows, dtype=bool),
        "levels": np.array(levels, dtype=np.int64),
    }
    for name, values in rows.items():
        np.save(folder / f"{name}.npy", values)
    result = {
        "seed": seed,
        "cleared": cleared,
        "steps": len(actions),
        "policy_turns": policy_turns,
        "seconds": round(seconds, 1),
        "lives": int(info.get("lives", 0)),
        "score": int(info.get("score", 0)),
        "route_hits": route_hits,
    }
    if chain:
        result.update(
            {
                "start_level": level,
                "stop_level": stop_level,
                "highest_level": final_level,
                "levels_cleared": levels_cleared,
                "lives_lost": int(info.get("lives_lost", 0)),
                "reached_stop": bool(stop_level is not None and final_level >= stop_level),
            }
        )
    return result


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--seeds", required=True, help="first-last")
    out.add_argument("--board", default="data/sim/board_l21.json")
    out.add_argument(
        "--random-directions",
        type=Path,
        default=None,
        help="runtime frightened-ghost direction table (.npy); never committed",
    )
    out.add_argument(
        "--route-dir",
        default="data/plans/routes_frames_plus/L21",
        help="single-level route folder; with --chain, the route folder for level 21 and above",
    )
    out.add_argument(
        "--route-root",
        type=Path,
        default=None,
        help="with --chain, root holding L1..L20 route folders (default: data/plans/sim_routes)",
    )
    out.add_argument(
        "--chain",
        action="store_true",
        help="record full games across levels with SimChainEnv and switch routes per level",
    )
    out.add_argument(
        "--start-level",
        type=int,
        default=None,
        help="displayed start level (default: 21 single-level, 1 with --chain)",
    )
    out.add_argument(
        "--stop-level",
        type=int,
        default=None,
        help="with --chain, stop when this displayed level is reached",
    )
    out.add_argument("--out", required=True)
    out.add_argument("--planner", choices=("python", "rust"), default="rust")
    out.add_argument(
        "--obs-mode",
        default="maze_turns",
        help="maze view to record and save as <obs-mode>.npy",
    )
    out.add_argument("--policy", default=None)
    out.add_argument("--policy-share", type=float, default=0.8)
    out.add_argument("--paths", type=int, default=None)
    out.add_argument("--retries", type=int, default=None)
    out.add_argument("--tiles", type=int, default=None)
    out.add_argument("--steps", type=int, default=None)
    out.add_argument("--replan", type=int, default=1)
    out.add_argument("--route-candidates", type=int, default=3)
    out.add_argument("--danger-weight", type=float, default=0.0)
    out.add_argument("--sticky", type=float, default=0.25)
    out.add_argument("--delay", type=int, default=30)
    out.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="step limit per game (default: 5000 single-level, 30000 with --chain)",
    )
    out.add_argument("--workers", type=int, default=8)
    return out


def main(argv: list[str] | None = None) -> None:
    parser_ = parser()
    args = parser_.parse_args(argv)
    if not 0.0 <= args.policy_share <= 1.0:
        parser_.error("--policy-share must be in [0, 1]")
    if args.chain:
        start_level = 1 if args.start_level is None else args.start_level
        if not 1 <= start_level <= 256:
            parser_.error("--start-level must be in 1..256")
        if args.stop_level is not None:
            if not 1 <= args.stop_level <= 256:
                parser_.error("--stop-level must be in 1..256")
            if args.stop_level <= start_level:
                parser_.error("--stop-level must be greater than --start-level")
        routes_root = (
            args.route_root if args.route_root is not None else Path("data/plans/sim_routes")
        )
    else:
        if args.stop_level is not None:
            parser_.error("--stop-level requires --chain")
        if args.route_root is not None:
            parser_.error("--route-root requires --chain")
        start_level = 21 if args.start_level is None else args.start_level
        if not 1 <= start_level <= 256:
            parser_.error("--start-level must be in 1..256")
        routes_root = None
    max_steps = (
        args.max_steps if args.max_steps is not None else (30000 if args.chain else 5000)
    )
    defaults = (
        {"paths": 24, "retries": 4, "tiles": 72, "steps": 96}
        if args.planner == "rust"
        else {"paths": 16, "retries": 3, "tiles": 48, "steps": 64}
    )
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    first, last = map(int, args.seeds.split("-"))
    work = {
        "board": args.board,
        "route_dir": args.route_dir,
        "out": args.out,
        "policy": args.policy,
        "policy_share": args.policy_share,
        "paths": args.paths,
        "retries": args.retries,
        "tiles": args.tiles,
        "steps": args.steps,
        "replan": args.replan,
        "route_candidates": args.route_candidates,
        "danger_weight": args.danger_weight,
        "sticky": args.sticky,
        "delay": args.delay,
        "max_steps": max_steps,
        "random_directions": load_random_directions(args.random_directions),
        "planner": args.planner,
        "obs_mode": args.obs_mode,
        "chain": args.chain,
        "start_level": start_level,
        "stop_level": args.stop_level,
        "routes_root": routes_root,
    }
    results = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        jobs = {pool.submit(record, seed, **work): seed for seed in range(first, last + 1)}
        for done in as_completed(jobs):
            failed = done.exception()
            row = {"seed": jobs[done], "error": repr(failed)} if failed else done.result()
            results.append(row)
            print(json.dumps(row), flush=True)
    errors = [row for row in results if "error" in row]
    if errors:
        raise SystemExit(f"{len(errors)} games failed")
    summary = {
        "games": len(results),
        "cleared": sum(int(row["cleared"]) for row in results),
        "mean_steps": round(sum(row["steps"] for row in results) / len(results), 1),
    }
    if args.chain:
        summary |= {
            "start_level": start_level,
            "stop_level": args.stop_level,
            "levels_cleared": sum(int(row.get("levels_cleared", 0)) for row in results),
        }
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
