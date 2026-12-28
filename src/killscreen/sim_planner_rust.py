"""Route-guided Pac-Man planner with Rust rollout evaluation.

Candidate paths are built in Python from the recorded route and dot-seeking walks, then
evaluated in one batch by the Rust rollout engine (`killscreen_sim.PySim.evaluate_paths`).
The Rust engine models sticky actions with deterministic random masks (optionally shared
across candidates) and reports mean/worst scores, death and clear rates, and per-trial
outcomes. Candidate generation covers every legal first move, and low-scoring danger
states are re-evaluated with extra trials before choosing. No real board or route data is
committed; tests use synthetic boards and routes.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from killscreen.sim_planner import (
    ACTION_INDEX,
    ACTIONS,
    BACK,
    MazeGraph,
    RouteData,
    _parse_seeds,
)


def _eaten_from_state(state: dict[str, Any], maze: MazeGraph) -> set[int]:
    mask = state.get("_eaten_mask") or ()
    eaten: set[int] = set()
    if not mask:
        return eaten
    for tile in maze.dots:
        byte = tile // 8
        if byte < len(mask) and (int(mask[byte]) >> (tile % 8)) & 1:
            eaten.add(tile)
    return eaten


class RustRoutePlanner:
    """Route-guided planner backed by the Rust rollout accelerator."""

    def __init__(
        self,
        env: Any,
        route_dir: str | Path | None = None,
        board: dict[str, Any] | str | Path | None = None,
        *,
        seed: int = 0,
        paths: int = 24,
        retries: int = 4,
        tiles: int = 72,
        steps: int = 96,
        replan: int = 1,
        sticky: float | None = None,
        max_distance: float | None = None,
        route_candidates: int = 3,
        danger_weight: float = 0.0,
        danger_radius: float = 4.0,
        step_danger_weight: float = 0.0,
        death_penalty: float = 120.0,
        death_step_bonus: float = 1.0,
        risk_weight: float = 0.25,
        ghost_weight: float = 1.0,
        rollout_sticky: float | None = None,
        common_random: bool = False,
        keep_previous: bool = True,
        route_bonus: float = 0.0,
        route_actions: bool = False,
        trials: int | None = None,
        clear_bonus: float = 40.0,
        dot_weight: float = 1.0,
        dot_decay_steps: float = 200.0,
        progress_weight: float = 0.25,
        progress_cap: float = 40.0,
        action_frames: int = 4,
        adaptive: bool = True,
        danger_threshold: float = 5.0,
        adaptive_trials: int = 24,
        endgame_dots: int = 16,
        recover_path: bool = False,
        adversarial_stickies: int = 0,
        recover_ghost_weight: float = 0.0,
        recover_greedy: bool = False,
        adversarial_double_stickies: int = 0,
        adversarial_triple_stickies: int = 0,
        max_dots_diff: int | None = None,
        adaptive_paths: int = 0,
        adaptive_on_death: bool = False,
        threads: int = 1,
        death_rate_weight: float = 0.0,
        adaptive_death_threshold: float | None = None,
        adaptive_steps: int = 0,
        expectimax: bool = False,
        expectimax_horizon: int = 20,
        expectimax_beam: int = 24,
        expectimax_risk: float = 0.25,
        expectimax_death_penalty: float = 1000.0,
        expectimax_clear_bonus: float = 500.0,
        expectimax_dot_reward: float = 10.0,
        expectimax_progress_weight: float = 1.0,
        expectimax_danger_weight: float = 1.0,
        expectimax_threads: int = 1,
        expectimax_survival_reward: float = 1.0,
        path_lookahead: int = 4,
        death_tolerance: float | None = None,
        near_route_candidates: int = 0,
        route_dots_diff: int = 20,
        route_max_tile_distance: int = 12,
    ) -> None:
        self.env = env
        if board is None:
            board_data = getattr(env, "board", None)
            if board_data is None:
                board_data = json.loads(env.board_json)
        elif isinstance(board, (str, Path)):
            path = Path(board)
            board_data = json.loads(path.read_text()) if path.exists() else json.loads(str(board))
        else:
            board_data = dict(board)
        self.board = board_data
        self.maze = MazeGraph(self.board)
        self.route = (
            RouteData(route_dir, self.maze, max_distance=max_distance)
            if route_dir is not None
            else None
        )
        self.use_route_actions = bool(route_actions)
        self.route_actions: list[int] | None = None
        if self.use_route_actions and route_dir is not None:
            actions_path = Path(route_dir) / "actions.npy"
            if actions_path.exists():
                self.route_actions = [int(v) for v in np.load(actions_path).tolist()]
        self.rng = random.Random(seed)
        self.paths = int(paths)
        self.retries = int(retries)
        self.trials = int(retries + 1 if trials is None else trials)
        self.TILES = int(tiles)
        self.STEPS = int(steps)
        self.replan = max(1, int(replan))
        if sticky is None:
            sticky = float(getattr(env, "sticky_action_prob", 0.25))
        self.sticky = float(sticky)
        self.route_candidates = max(1, int(route_candidates))
        self.danger_weight = float(danger_weight)
        self.danger_radius = float(danger_radius)
        self.step_danger_weight = float(step_danger_weight)
        self.death_penalty = float(death_penalty)
        self.death_step_bonus = float(death_step_bonus)
        self.risk_weight = min(1.0, max(0.0, float(risk_weight)))
        self.ghost_weight = float(ghost_weight)
        self.rollout_sticky = self.sticky if rollout_sticky is None else float(rollout_sticky)
        self.common_random = bool(common_random)
        self.keep_previous = bool(keep_previous)
        self.route_bonus = float(route_bonus)
        self.clear_bonus = float(clear_bonus)
        self.dot_weight = float(dot_weight)
        self.dot_decay_steps = float(dot_decay_steps)
        self.progress_weight = float(progress_weight)
        self.progress_cap = float(progress_cap)
        self.action_frames = int(action_frames)
        self.adaptive = bool(adaptive)
        self.danger_threshold = float(danger_threshold)
        self.adaptive_trials = max(1, int(adaptive_trials))
        self.endgame_dots = max(0, int(endgame_dots))
        self.recover_path = bool(recover_path)
        self.adversarial_stickies = max(0, int(adversarial_stickies))
        self.recover_ghost_weight = float(recover_ghost_weight)
        self.recover_greedy = bool(recover_greedy)
        self.adversarial_double_stickies = max(0, int(adversarial_double_stickies))
        self.adversarial_triple_stickies = max(0, int(adversarial_triple_stickies))
        self.max_dots_diff = None if max_dots_diff is None else max(0, int(max_dots_diff))
        self.adaptive_paths = max(0, int(adaptive_paths))
        self.adaptive_on_death = bool(adaptive_on_death)
        self.threads = max(1, int(threads))
        self.death_rate_weight = float(death_rate_weight)
        self.adaptive_death_threshold = (
            None if adaptive_death_threshold is None else float(adaptive_death_threshold)
        )
        self.adaptive_steps = max(0, int(adaptive_steps))
        self.expectimax = bool(expectimax)
        self.expectimax_horizon = max(1, int(expectimax_horizon))
        self.expectimax_beam = max(1, int(expectimax_beam))
        self.expectimax_risk = min(1.0, max(0.0, float(expectimax_risk)))
        self.expectimax_death_penalty = float(expectimax_death_penalty)
        self.expectimax_clear_bonus = float(expectimax_clear_bonus)
        self.expectimax_dot_reward = float(expectimax_dot_reward)
        self.expectimax_progress_weight = float(expectimax_progress_weight)
        self.expectimax_danger_weight = float(expectimax_danger_weight)
        self.expectimax_threads = max(1, int(expectimax_threads))
        self.expectimax_survival_reward = float(expectimax_survival_reward)
        self.path_lookahead = max(1, int(path_lookahead))
        self.death_tolerance = None if death_tolerance is None else max(0.0, float(death_tolerance))
        self.near_route_candidates = max(0, int(near_route_candidates))
        self.route_dots_diff = max(0, int(route_dots_diff))
        self.route_max_tile_distance = max(0, int(route_max_tile_distance))
        self._live_state: dict[str, Any] = {}
        self.path: list[int] | None = None
        self.at = 0
        self.age = 0
        self.scores: dict[str, float] | None = None
        self.plans = 0
        self.route_hits = 0
        self.action_choices = 0
        self.adaptive_plans = 0
        self.last_kind: str | None = None

    def forget(self) -> None:
        self.path = None
        self.at = 0
        self.age = 0
        self.scores = None

    @staticmethod
    def _is_live(state: dict[str, Any]) -> bool:
        return state.get("level_substate") == 3 and not state.get("death_flag")

    def _move_between(self, start: int, end: int) -> str | None:
        return self.maze.edge_move.get(start, {}).get(end)

    def _follow(self, here: int) -> tuple[int, str | None]:
        path = self.path
        if path is None:
            return self.at, None
        for index in range(self.at, min(self.at + 4, len(path))):
            if path[index] == here:
                if index + 1 < len(path):
                    return index, self._move_between(here, path[index + 1])
                return index, None
        if self.at < len(path):
            move = self._move_between(here, path[self.at])
            if move is not None:
                return self.at, move
        return self.at, None

    def _ghost_penalty(self, tile: int, threat: dict[int, int] | None) -> float:
        if threat is None or self.ghost_weight <= 0.0:
            return 0.0
        gap = threat.get(tile, 8)
        return self.ghost_weight * max(0, 8 - min(gap, 8))

    def _walk(
        self,
        at: int,
        heading: str,
        distance: dict[int, int],
        greed: float,
        first: str | None = None,
        remaining: set[int] | None = None,
        threat: dict[int, int] | None = None,
    ) -> list[int]:
        path = [at]
        seen = {at}
        left = set(remaining) if remaining is not None and len(remaining) <= 32 else None
        if left is not None:
            left.discard(at)
        back = BACK.get(heading) if self.rng.random() < 0.75 else None
        if first is not None and first in self.maze.next.get(at, {}):
            at = self.maze.next[at][first]
            back = BACK[first]
            path.append(at)
            seen.add(at)
            if left is not None:
                left.discard(at)
        while len(path) < self.TILES:
            ways = self.maze.next.get(at, {})
            if not ways:
                break
            options = [move for move in ways if move != back] or list(ways)
            if self.rng.random() < greed:
                if left:
                    move = min(
                        options,
                        key=lambda m: (
                            20 * (ways[m] in seen)
                            + (
                                0
                                if ways[m] in left
                                else min(
                                    self.maze.distances_from(ways[m]).get(dot, 99) for dot in left
                                )
                            )
                            + self._ghost_penalty(ways[m], threat),
                            self.rng.random(),
                        ),
                    )
                else:
                    move = min(
                        options,
                        key=lambda m: (
                            20 * (ways[m] in seen)
                            + distance.get(ways[m], 99)
                            + self._ghost_penalty(ways[m], threat)
                            + self.rng.random()
                        ),
                    )
            else:
                move = self.rng.choice(options)
            at = ways[move]
            back = BACK[move]
            path.append(at)
            seen.add(at)
            if left is not None:
                left.discard(at)
                if not left:
                    break
        return path

    def _early_action(self, path: list[int], index: int, here: int) -> str | None:
        if index + 2 >= len(path) or path[index] != here:
            return None
        dir_code = int(self._live_state.get("pacman_dir", 0))
        if not 1 <= dir_code < len(ACTIONS):
            return None
        if ACTIONS[dir_code] not in self.maze.next.get(here, {}):
            return None
        first = self._move_between(path[index], path[index + 1])
        if first is None:
            return None
        current = first
        k = index + 1
        while k + 1 < len(path):
            nxt = self._move_between(path[k], path[k + 1])
            if nxt is None:
                return None
            if nxt != current:
                if nxt in self.maze.next.get(here, {}):
                    return None
                for tile in path[index + 1 : k]:
                    if nxt in self.maze.next.get(tile, {}):
                        return None
                return nxt
            current = nxt
            k += 1
        return None

    def _first_move(self, path: list[int], here: int) -> str | None:
        for index in range(min(4, len(path))):
            if path[index] == here:
                if index + 1 < len(path):
                    early = self._early_action(path, index, here)
                    if early is not None:
                        return early
                    return self._move_between(here, path[index + 1])
                return None
        if path:
            return self._move_between(here, path[0])
        return None

    def _candidates(
        self,
        here: int,
        last_action: int,
        live_state: dict[str, Any],
        remaining: set[int],
        paths_limit: int | None = None,
    ) -> tuple[list[tuple[list[int], bool]], list[tuple[list[int], list[int], bool]]]:
        path_cap = self.paths if paths_limit is None else int(paths_limit)
        distance = self.maze.distances(remaining)
        threat: dict[int, int] | None = None
        if self.ghost_weight > 0.0:
            ghost_tiles: set[int] = set()
            for name in ("blinky", "pinky", "inky", "clyde"):
                if live_state.get(f"{name}_state", 0) != 0:
                    continue
                gx = live_state.get(f"{name}_x")
                gy = live_state.get(f"{name}_y")
                if gx is None or gy is None:
                    continue
                tile = self.maze.tile_index(int(gx), int(gy))
                if tile >= 0:
                    ghost_tiles.add(tile)
            if ghost_tiles:
                threat = self.maze.distances(ghost_tiles)
        tries: list[tuple[list[int], bool]] = []
        action_tries: list[tuple[list[int], list[int], bool]] = []
        seen_paths: set[tuple[int, ...]] = set()
        seen_actions: set[tuple[int, ...]] = set()
        if self.keep_previous and self.path is not None and here in self.path[:-1]:
            previous = list(self.path[self.path.index(here) : self.TILES])
            if len(previous) < self.TILES and len(previous) >= 2:
                heading = self._move_between(previous[-2], previous[-1])
                if heading is not None:
                    previous += self._walk(
                        previous[-1],
                        heading,
                        distance,
                        0.8,
                        remaining=remaining,
                        threat=threat,
                    )[1:]
            key = tuple(previous[: self.TILES])
            if len(key) >= 2 and key not in seen_paths:
                seen_paths.add(key)
                tries.append((list(key), False))
        if self.route is not None:
            for frame in self.route.matches(
                live_state, self.route_candidates, max_dots_diff=self.max_dots_diff
            ):
                suffix = self.route.suffix(frame)
                kept: list[int] | None = None
                if len(suffix) >= 2 and suffix[0] == here:
                    kept = list(suffix[: self.TILES])
                    if len(kept) < self.TILES and len(kept) >= 2:
                        heading = self._move_between(kept[-2], kept[-1])
                        if heading is not None:
                            kept += self._walk(
                                kept[-1],
                                heading,
                                distance,
                                0.8,
                                remaining=remaining,
                                threat=threat,
                            )[1:]
                    key = tuple(kept[: self.TILES])
                    if key not in seen_paths:
                        seen_paths.add(key)
                        self.route_hits += 1
                        tries.append((list(key), True))
                if (
                    self.use_route_actions
                    and self.route_actions is not None
                    and frame < len(self.route_actions)
                ):
                    seq: list[int] = []
                    for step in range(self.STEPS):
                        index = frame + step * self.action_frames
                        if index >= len(self.route_actions):
                            break
                        window = self.route_actions[
                            index : min(index + self.action_frames, len(self.route_actions))
                        ]
                        seq.append(max(window, key=window.count))
                    if seq:
                        action_key = tuple(seq)
                        if action_key not in seen_actions:
                            seen_actions.add(action_key)
                            stored_path = (
                                list(kept)
                                if kept is not None
                                else list(self.route.suffix(frame)[: self.TILES])
                            )
                            action_tries.append((seq, stored_path, True))
        if self.route is not None and self.near_route_candidates > 0:
            for frame in self.route.matches_near(
                live_state,
                self.maze,
                self.near_route_candidates,
                max_dots_diff=self.route_dots_diff,
                max_tile_distance=self.route_max_tile_distance,
            ):
                target = self.route.tiles[frame]
                lead = self.maze.path_to(here, target)
                if not lead:
                    continue
                suffix = self.route.suffix(frame)
                kept = list(lead)
                if suffix and suffix[0] == target:
                    kept.extend(suffix[1:])
                kept = kept[: self.TILES]
                if len(kept) < self.TILES and len(kept) >= 2:
                    heading = self._move_between(kept[-2], kept[-1])
                    if heading is not None:
                        kept += self._walk(
                            kept[-1],
                            heading,
                            distance,
                            0.8,
                            remaining=remaining,
                            threat=threat,
                        )[1:]
                key = tuple(kept[: self.TILES])
                if len(key) >= 2 and key not in seen_paths:
                    seen_paths.add(key)
                    self.route_hits += 1
                    tries.append((list(key), True))
        ways = list(self.maze.next.get(here, {}).keys())
        if not ways:
            return tries, action_tries
        heading = ACTIONS[last_action] if 0 <= last_action < len(ACTIONS) else "noop"
        represented = {
            move
            for path, _ in tries
            if (move := self._first_move(path, here)) is not None
        }
        for index, way in enumerate(ways):
            if way in represented:
                continue
            greed = (0.8, 0.45, 0.2, 0.65)[index % 4]
            tries.append(
                (
                    self._walk(
                        here,
                        heading,
                        distance,
                        greed,
                        way,
                        remaining=remaining,
                        threat=threat,
                    ),
                    False,
                )
            )
        while len(tries) < path_cap:
            greed = self.rng.choice((0.9, 0.6, 0.2))
            turn = len(tries)
            first = ways[turn // 2 % len(ways)] if turn % 2 else None
            tries.append(
                (
                    self._walk(
                        here,
                        heading,
                        distance,
                        greed,
                        first,
                        remaining=remaining,
                        threat=threat,
                    ),
                    False,
                )
            )
        return tries, action_tries

    def _aggregate(self, score: dict[str, Any], is_route: bool) -> float:
        value = (1.0 - self.risk_weight) * float(score["mean"]) + self.risk_weight * float(
            score["min"]
        )
        value -= self.death_rate_weight * float(score["death_rate"])
        if is_route:
            value += self.route_bonus
        return value

    def _score_candidates(
        self,
        here: int,
        path_candidates: list[tuple[list[int], bool]],
        action_candidates: list[tuple[list[int], list[int], bool]],
        config: dict[str, Any],
        seed: int,
    ) -> tuple[list[int], int | None, str | None, float, dict[str, float], bool, float]:
        path_scores = []
        if path_candidates:
            result = self.env._sim.evaluate_paths(
                [
                    [tile if tile >= 0 else 0xFFFF for tile in path]
                    for path, _ in path_candidates
                ],
                json.dumps(config),
            )
            path_scores = result["scores"]
        action_scores = []
        if action_candidates:
            action_config = dict(config)
            action_config["seed"] = seed ^ 0xA5A5A5A5A5A5A5A5
            result = self.env._sim.evaluate_actions(
                [seq for seq, _, _ in action_candidates],
                json.dumps(action_config),
            )
            action_scores = result["scores"]
        scored: list[tuple[float, list[int], int | None, str | None, float]] = []
        move_scores: dict[str, float] = {}
        for (path, is_route), score in zip(path_candidates, path_scores, strict=True):
            value = self._aggregate(score, is_route)
            move = self._first_move(path, here) if len(path) > 1 else None
            if move is not None and (move not in move_scores or value > move_scores[move]):
                move_scores[move] = value
            scored.append(
                (
                    value,
                    list(path),
                    ACTION_INDEX[move] if move is not None else None,
                    "path",
                    float(score["death_rate"]),
                )
            )
        for (seq, path, is_route), score in zip(action_candidates, action_scores, strict=True):
            value = self._aggregate(score, is_route)
            move = ACTIONS[seq[0]] if 0 <= seq[0] < len(ACTIONS) else None
            if move is not None and (move not in move_scores or value > move_scores[move]):
                move_scores[move] = value
            scored.append(
                (
                    value,
                    list(path) if path else [here],
                    int(seq[0]),
                    "action",
                    float(score["death_rate"]),
                )
            )
        eligible = scored
        if self.death_tolerance is not None and scored:
            minimum = min(item[4] for item in scored)
            eligible = [item for item in scored if item[4] <= minimum + self.death_tolerance]
        best_value = float("-inf")
        best_path: list[int] = [here]
        best_action: int | None = None
        best_kind: str | None = None
        best_death_rate = 0.0
        for value, path, action, kind, death_rate in eligible:
            if value > best_value:
                best_value = value
                best_path = path
                best_action = action
                best_kind = kind
                best_death_rate = death_rate
        any_death = any(float(score["death_rate"]) > 0.0 for score in path_scores) or any(
            float(score["death_rate"]) > 0.0 for score in action_scores
        )
        return (
            best_path,
            best_action,
            best_kind,
            best_value,
            move_scores,
            any_death,
            best_death_rate,
        )

    def _plan(
        self,
        here: int,
        last_action: int,
        live_state: dict[str, Any],
        remaining: set[int],
    ) -> tuple[list[int], int | None]:
        self.plans += 1
        self._live_state = live_state
        path_candidates, action_candidates = self._candidates(
            here, last_action, live_state, remaining
        )
        if not path_candidates and not action_candidates:
            return [here], None
        seed = self.rng.getrandbits(64)
        config = {
            "steps": self.STEPS,
            "action_frames": self.action_frames,
            "sticky_prob": self.rollout_sticky,
            "death_penalty": self.death_penalty,
            "death_step_bonus": self.death_step_bonus,
            "clear_bonus": self.clear_bonus,
            "dot_weight": self.dot_weight,
            "dot_decay_steps": self.dot_decay_steps,
            "progress_weight": self.progress_weight,
            "progress_cap": self.progress_cap,
            "danger_weight": self.danger_weight,
            "danger_radius": self.danger_radius,
            "step_danger_weight": self.step_danger_weight,
            "trials": self.trials,
            "seed": seed,
            "common_random": self.common_random,
            "last_action": int(last_action),
            "stop_at_end": True,
            "risk_weight": self.risk_weight,
            "recover_path": self.recover_path,
            "adversarial_stickies": self.adversarial_stickies,
            "recover_ghost_weight": self.recover_ghost_weight,
            "recover_greedy": self.recover_greedy,
            "adversarial_double_stickies": self.adversarial_double_stickies,
            "adversarial_triple_stickies": self.adversarial_triple_stickies,
            "threads": self.threads,
            "path_lookahead": self.path_lookahead,
        }
        (
            best_path,
            best_action,
            best_kind,
            best_value,
            move_scores,
            any_death,
            best_death_rate,
        ) = self._score_candidates(here, path_candidates, action_candidates, config, seed)
        endgame_danger = self.endgame_dots > 0 and len(remaining) <= self.endgame_dots
        if self.adaptive and (
            best_value < self.danger_threshold
            or endgame_danger
            or (self.adaptive_on_death and any_death)
            or (
                self.adaptive_death_threshold is not None
                and best_death_rate >= self.adaptive_death_threshold
            )
        ):
            self.adaptive_plans += 1
            if self.adaptive_paths > self.paths:
                base_paths = list(path_candidates)
                base_actions = list(action_candidates)
                extra_paths, extra_actions = self._candidates(
                    here, last_action, live_state, remaining, paths_limit=self.adaptive_paths
                )
                seen_paths = {tuple(path) for path, _ in base_paths}
                for path, is_route in extra_paths:
                    key = tuple(path)
                    if key not in seen_paths:
                        seen_paths.add(key)
                        base_paths.append((path, is_route))
                seen_actions = {tuple(seq) for seq, _, _ in base_actions}
                for seq, path, is_route in extra_actions:
                    key = tuple(seq)
                    if key not in seen_actions:
                        seen_actions.add(key)
                        base_actions.append((seq, path, is_route))
                path_candidates, action_candidates = base_paths, base_actions
            adaptive_seed = self.rng.getrandbits(64)
            adaptive_config = dict(config)
            adaptive_config["trials"] = self.adaptive_trials
            if self.adaptive_steps > 0:
                adaptive_config["steps"] = max(self.STEPS, self.adaptive_steps)
            adaptive_config["seed"] = adaptive_seed
            (
                best_path,
                best_action,
                best_kind,
                best_value,
                move_scores,
                _any_death,
                _best_death_rate,
            ) = self._score_candidates(
                here, path_candidates, action_candidates, adaptive_config, adaptive_seed
            )
        if best_kind == "action":
            self.action_choices += 1
        self.last_kind = best_kind
        self.scores = move_scores
        return best_path, best_action

    def choose(self, last_action: int) -> int:
        env = self.env
        state = env.last_state
        if not self._is_live(state):
            self.forget()
            return 0
        if self.expectimax:
            self.plans += 1
            config = {
                "horizon_steps": self.expectimax_horizon,
                "action_frames": self.action_frames,
                "sticky_prob": self.sticky,
                "chance_risk_weight": self.expectimax_risk,
                "beam_width": self.expectimax_beam,
                "death_penalty": self.expectimax_death_penalty,
                "clear_bonus": self.expectimax_clear_bonus,
                "dot_reward": self.expectimax_dot_reward,
                "survival_reward": self.expectimax_survival_reward,
                "progress_weight": self.expectimax_progress_weight,
                "danger_weight": self.expectimax_danger_weight,
                "last_action": int(last_action),
                "threads": self.expectimax_threads,
            }
            result = json.loads(env._sim.plan_expectimax(json.dumps(config)))
            self.scores = {
                ACTIONS[i]: float(result["q_values"][i]) for i in range(len(ACTIONS))
            }
            self.last_kind = "expectimax"
            self.age += 1
            return int(result["action"])
        here = self.maze.tile_index(int(state["pacman_x"]), int(state["pacman_y"]))
        move: str | None = None
        action: int | None = None
        self.scores = None
        if self.path is not None and self.age < self.replan:
            self.at, move = self._follow(here)
        remaining = self.maze.dots - _eaten_from_state(state, self.maze)
        if move is None and action is None and here in self.maze.next and remaining:
            self.path, action = self._plan(here, int(last_action), state, remaining)
            self.at = 0
            if action is None:
                self.at, move = self._follow(here)
            self.age = 0
        self.age += 1
        if action is not None:
            return action
        if move is None:
            return int(last_action)
        return ACTION_INDEX[move]


def evaluate_seed(
    seed: int,
    *,
    board: str | Path,
    route_dir: str | Path | None,
    level: int = 21,
    sticky: float = 0.25,
    start_delay_max_frames: int = 30,
    frame_skip: int = 4,
    obs_mode: str = "maze_turns",
    max_steps: int = 5000,
    paths: int = 24,
    retries: int = 4,
    tiles: int = 72,
    steps: int = 96,
    replan: int = 1,
    route_candidates: int = 3,
    danger_weight: float = 0.0,
    danger_radius: float = 4.0,
    step_danger_weight: float = 0.0,
    death_penalty: float = 120.0,
    death_step_bonus: float = 1.0,
    risk_weight: float = 0.25,
    ghost_weight: float = 1.0,
    rollout_sticky: float | None = None,
    common_random: bool = False,
    keep_previous: bool = True,
    route_bonus: float = 0.0,
    route_actions: bool = False,
    trials: int | None = None,
    clear_bonus: float = 40.0,
    dot_weight: float = 1.0,
    dot_decay_steps: float = 200.0,
    progress_weight: float = 0.25,
    progress_cap: float = 40.0,
    action_frames: int = 4,
    adaptive: bool = True,
    danger_threshold: float = 5.0,
    adaptive_trials: int = 24,
    endgame_dots: int = 16,
    recover_path: bool = False,
    adversarial_stickies: int = 0,
    recover_ghost_weight: float = 0.0,
    recover_greedy: bool = False,
    adversarial_double_stickies: int = 0,
    adversarial_triple_stickies: int = 0,
    max_dots_diff: int | None = None,
    adaptive_paths: int = 0,
    adaptive_on_death: bool = False,
    threads: int = 1,
    death_rate_weight: float = 0.0,
    adaptive_death_threshold: float | None = None,
    adaptive_steps: int = 0,
    expectimax: bool = False,
    expectimax_horizon: int = 20,
    expectimax_beam: int = 24,
    expectimax_risk: float = 0.25,
    expectimax_death_penalty: float = 1000.0,
    expectimax_clear_bonus: float = 500.0,
    expectimax_dot_reward: float = 10.0,
    expectimax_progress_weight: float = 1.0,
    expectimax_danger_weight: float = 1.0,
    expectimax_threads: int = 1,
    expectimax_survival_reward: float = 1.0,
    path_lookahead: int = 4,
    death_tolerance: float | None = None,
    near_route_candidates: int = 0,
    route_dots_diff: int = 20,
    route_max_tile_distance: int = 12,
    planner_seed: int | None = None,
) -> dict[str, Any]:
    """Play one level-21 game with ``SimPacmanEnv`` and ``RustRoutePlanner``."""
    from killscreen.sim_env import SimPacmanEnv

    env = SimPacmanEnv(
        board,
        level=level,
        sticky_action_prob=sticky,
        start_delay_max_frames=start_delay_max_frames,
        frame_skip=frame_skip,
        obs_mode=obs_mode,
    )
    obs, info = env.reset(seed=seed)
    del obs
    raw_level = int(info["level"])
    planner = RustRoutePlanner(
        env,
        route_dir,
        board,
        seed=seed if planner_seed is None else planner_seed,
        paths=paths,
        retries=retries,
        tiles=tiles,
        steps=steps,
        replan=replan,
        sticky=sticky,
        route_candidates=route_candidates,
        danger_weight=danger_weight,
        danger_radius=danger_radius,
        step_danger_weight=step_danger_weight,
        death_penalty=death_penalty,
        death_step_bonus=death_step_bonus,
        risk_weight=risk_weight,
        ghost_weight=ghost_weight,
        rollout_sticky=rollout_sticky,
        common_random=common_random,
        keep_previous=keep_previous,
        route_bonus=route_bonus,
        route_actions=route_actions,
        trials=trials,
        clear_bonus=clear_bonus,
        dot_weight=dot_weight,
        dot_decay_steps=dot_decay_steps,
        progress_weight=progress_weight,
        progress_cap=progress_cap,
        action_frames=action_frames,
        adaptive=adaptive,
        danger_threshold=danger_threshold,
        adaptive_trials=adaptive_trials,
        endgame_dots=endgame_dots,
        recover_path=recover_path,
        adversarial_stickies=adversarial_stickies,
        recover_ghost_weight=recover_ghost_weight,
        recover_greedy=recover_greedy,
        adversarial_double_stickies=adversarial_double_stickies,
        adversarial_triple_stickies=adversarial_triple_stickies,
        max_dots_diff=max_dots_diff,
        adaptive_paths=adaptive_paths,
        adaptive_on_death=adaptive_on_death,
        threads=threads,
        death_rate_weight=death_rate_weight,
        adaptive_death_threshold=adaptive_death_threshold,
        adaptive_steps=adaptive_steps,
        expectimax=expectimax,
        expectimax_horizon=expectimax_horizon,
        expectimax_beam=expectimax_beam,
        expectimax_risk=expectimax_risk,
        expectimax_death_penalty=expectimax_death_penalty,
        expectimax_clear_bonus=expectimax_clear_bonus,
        expectimax_dot_reward=expectimax_dot_reward,
        expectimax_progress_weight=expectimax_progress_weight,
        expectimax_danger_weight=expectimax_danger_weight,
        expectimax_threads=expectimax_threads,
        expectimax_survival_reward=expectimax_survival_reward,
        path_lookahead=path_lookahead,
        death_tolerance=death_tolerance,
        near_route_candidates=near_route_candidates,
        route_dots_diff=route_dots_diff,
        route_max_tile_distance=route_max_tile_distance,
    )
    began = time.perf_counter()
    cleared = False
    steps_played = 0
    terminated = truncated = False
    while steps_played < max_steps:
        action = planner.choose(int(env._last_action))
        obs, _reward, terminated, truncated, info = env.step(action)
        del obs
        steps_played += 1
        if int(info["level"]) > raw_level:
            cleared = True
            break
        if terminated or truncated:
            break
    seconds = time.perf_counter() - began
    lives_left = int(info.get("lives", 0))
    lives_lost = 3 - lives_left
    result = {
        "seed": int(seed),
        "cleared": bool(cleared),
        "lives_left": lives_left,
        "lives_lost": lives_lost,
        "steps": steps_played,
        "dots_eaten": int(info.get("dots_eaten") or 0),
        "score": int(info.get("score") or 0),
        "plans": planner.plans,
        "route_hits": planner.route_hits,
        "seconds": round(seconds, 3),
        "seconds_per_step": round(seconds / max(1, steps_played), 5),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
    env.close()
    return result


def _worker(task: dict[str, Any]) -> dict[str, Any]:
    return evaluate_seed(**task)


def run_evaluation(
    seeds: list[int],
    *,
    workers: int = 1,
    progress: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    tasks = [{"seed": seed, **kwargs} for seed in seeds]
    began = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers <= 1:
        for task in tasks:
            row = _worker(task)
            results.append(row)
            if progress:
                print(json.dumps(row), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for row in pool.map(_worker, tasks):
                results.append(row)
                if progress:
                    print(json.dumps(row), flush=True)
    seconds = time.perf_counter() - began
    count = len(results)
    total_steps = sum(row["steps"] for row in results)
    summary = {
        "games": count,
        "boards_cleared": sum(1 for row in results if row["cleared"]),
        "clear_rate": round(sum(1 for row in results if row["cleared"]) / max(1, count), 4),
        "zero_death_clears": sum(
            1 for row in results if row["cleared"] and row["lives_lost"] == 0
        ),
        "mean_lives_lost": round(sum(row["lives_lost"] for row in results) / max(1, count), 3),
        "mean_steps": round(total_steps / max(1, count), 2),
        "mean_game_seconds": round(sum(row["seconds"] for row in results) / max(1, count), 3),
        "mean_seconds_per_step": round(
            sum(row["seconds_per_step"] for row in results) / max(1, count), 5
        ),
        "wall_seconds": round(seconds, 2),
        "workers": workers,
        "results": results,
    }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", required=True, help="path to runtime board JSON")
    parser.add_argument("--route-dir", default=None, help="directory with keys.npy and states.npy")
    parser.add_argument("--seeds", default="720000-720099", help="first-last or comma list")
    parser.add_argument("--level", type=int, default=21)
    parser.add_argument("--sticky", type=float, default=0.25)
    parser.add_argument("--start-delay-max-frames", type=int, default=30)
    parser.add_argument("--obs-mode", default="maze_turns")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--paths", type=int, default=24)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--tiles", type=int, default=72)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--replan", type=int, default=1)
    parser.add_argument("--route-candidates", type=int, default=3)
    parser.add_argument("--danger-weight", type=float, default=0.0)
    parser.add_argument("--danger-radius", type=float, default=4.0)
    parser.add_argument("--step-danger-weight", type=float, default=0.0)
    parser.add_argument("--death-penalty", type=float, default=120.0)
    parser.add_argument("--death-step-bonus", type=float, default=1.0)
    parser.add_argument("--risk-weight", type=float, default=0.25)
    parser.add_argument("--ghost-weight", type=float, default=1.0)
    parser.add_argument("--rollout-sticky", type=float, default=None)
    parser.add_argument("--common-random", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--keep-previous", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--route-bonus", type=float, default=0.0)
    parser.add_argument("--route-actions", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--danger-threshold", type=float, default=5.0)
    parser.add_argument("--adaptive-trials", type=int, default=24)
    parser.add_argument("--endgame-dots", type=int, default=16)
    parser.add_argument("--recover-path", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--adversarial-stickies", type=int, default=0)
    parser.add_argument("--recover-ghost-weight", type=float, default=0.0)
    parser.add_argument("--recover-greedy", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--adversarial-double-stickies", type=int, default=0)
    parser.add_argument("--adversarial-triple-stickies", type=int, default=0)
    parser.add_argument("--max-dots-diff", type=int, default=None)
    parser.add_argument("--adaptive-paths", type=int, default=0)
    parser.add_argument("--adaptive-on-death", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--death-rate-weight", type=float, default=0.0)
    parser.add_argument("--adaptive-death-threshold", type=float, default=None)
    parser.add_argument("--adaptive-steps", type=int, default=0)
    parser.add_argument("--expectimax", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--expectimax-horizon", type=int, default=20)
    parser.add_argument("--expectimax-beam", type=int, default=24)
    parser.add_argument("--expectimax-risk", type=float, default=0.25)
    parser.add_argument("--expectimax-death-penalty", type=float, default=1000.0)
    parser.add_argument("--expectimax-clear-bonus", type=float, default=500.0)
    parser.add_argument("--expectimax-dot-reward", type=float, default=10.0)
    parser.add_argument("--expectimax-progress-weight", type=float, default=1.0)
    parser.add_argument("--expectimax-danger-weight", type=float, default=1.0)
    parser.add_argument("--expectimax-threads", type=int, default=1)
    parser.add_argument("--expectimax-survival-reward", type=float, default=1.0)
    parser.add_argument("--path-lookahead", type=int, default=4)
    parser.add_argument("--death-tolerance", type=float, default=None)
    parser.add_argument("--near-route-candidates", type=int, default=0)
    parser.add_argument("--route-dots-diff", type=int, default=20)
    parser.add_argument("--route-max-tile-distance", type=int, default=12)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)
    summary = run_evaluation(
        _parse_seeds(args.seeds),
        workers=args.workers,
        board=args.board,
        route_dir=args.route_dir,
        level=args.level,
        sticky=args.sticky,
        start_delay_max_frames=args.start_delay_max_frames,
        obs_mode=args.obs_mode,
        max_steps=args.max_steps,
        paths=args.paths,
        retries=args.retries,
        trials=args.trials,
        tiles=args.tiles,
        steps=args.steps,
        replan=args.replan,
        route_candidates=args.route_candidates,
        danger_weight=args.danger_weight,
        danger_radius=args.danger_radius,
        step_danger_weight=args.step_danger_weight,
        death_penalty=args.death_penalty,
        death_step_bonus=args.death_step_bonus,
        risk_weight=args.risk_weight,
        ghost_weight=args.ghost_weight,
        rollout_sticky=args.rollout_sticky,
        common_random=args.common_random,
        keep_previous=args.keep_previous,
        route_bonus=args.route_bonus,
        route_actions=args.route_actions,
        adaptive=args.adaptive,
        danger_threshold=args.danger_threshold,
        adaptive_trials=args.adaptive_trials,
        endgame_dots=args.endgame_dots,
        recover_path=args.recover_path,
        adversarial_stickies=args.adversarial_stickies,
        recover_ghost_weight=args.recover_ghost_weight,
        recover_greedy=args.recover_greedy,
        adversarial_double_stickies=args.adversarial_double_stickies,
        adversarial_triple_stickies=args.adversarial_triple_stickies,
        max_dots_diff=args.max_dots_diff,
        adaptive_paths=args.adaptive_paths,
        adaptive_on_death=args.adaptive_on_death,
        threads=args.threads,
        death_rate_weight=args.death_rate_weight,
        adaptive_death_threshold=args.adaptive_death_threshold,
        adaptive_steps=args.adaptive_steps,
        expectimax=args.expectimax,
        expectimax_horizon=args.expectimax_horizon,
        expectimax_beam=args.expectimax_beam,
        expectimax_risk=args.expectimax_risk,
        expectimax_death_penalty=args.expectimax_death_penalty,
        expectimax_clear_bonus=args.expectimax_clear_bonus,
        expectimax_dot_reward=args.expectimax_dot_reward,
        expectimax_progress_weight=args.expectimax_progress_weight,
        expectimax_danger_weight=args.expectimax_danger_weight,
        expectimax_threads=args.expectimax_threads,
        expectimax_survival_reward=args.expectimax_survival_reward,
        path_lookahead=args.path_lookahead,
        death_tolerance=args.death_tolerance,
        near_route_candidates=args.near_route_candidates,
        route_dots_diff=args.route_dots_diff,
        route_max_tile_distance=args.route_max_tile_distance,
    )
    public = {key: value for key, value in summary.items() if key != "results"}
    print(json.dumps(public, sort_keys=True), flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
