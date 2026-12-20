"""Reward computation from RAM state transitions, driven by a RewardSpec."""

from __future__ import annotations

from killscreen.game import RewardSpec

# Pac-Man covers at most about a tile per step; a bigger change is a respawn.
MAX_TILES_PER_STEP = 2


def compute_reward(
    prev: dict[str, int],
    cur: dict[str, int],
    spec: RewardSpec,
    *,
    steps: int = 1,
) -> float:
    reward = 0.0

    if "score" in prev and "score" in cur and spec.score_scale:
        delta = cur["score"] - prev["score"]
        if delta < 0:
            # Score rolled over or reset: credit what is on the counter now.
            delta = cur["score"]
        reward += spec.score_scale * delta

    if "dots_remaining" in prev and "dots_remaining" in cur and spec.dot_eaten:
        eaten = prev["dots_remaining"] - cur["dots_remaining"]
        if eaten > 0:
            reward += spec.dot_eaten * eaten

    if "ghosts_eaten" in prev and "ghosts_eaten" in cur and spec.ghost_eaten:
        eaten = cur["ghosts_eaten"] - prev["ghosts_eaten"]
        if eaten > 0:
            reward += spec.ghost_eaten * eaten

    if "lives" in prev and "lives" in cur and spec.death_penalty:
        lost = prev["lives"] - cur["lives"]
        if lost > 0:
            reward += spec.death_penalty * lost

    if "level" in prev and "level" in cur and spec.level_clear_bonus:
        cleared = cur["level"] - prev["level"]
        if cleared > 0:
            reward += spec.level_clear_bonus * cleared

    if spec.time_penalty:
        reward += spec.time_penalty * steps

    if spec.potential_field and spec.potential_scale:
        field = spec.potential_field
        if field in prev and field in cur:
            reward += spec.potential_scale * (cur[field] - prev[field])

    if spec.dot_distance_scale and "dot_distance" in prev and "dot_distance" in cur:
        closer = prev["dot_distance"] - cur["dot_distance"]
        # Eating a dot moves the target, so only steps with the same dots count.
        same_dots = prev["dots_remaining"] == cur["dots_remaining"]
        if same_dots and abs(closer) <= MAX_TILES_PER_STEP:
            reward += spec.dot_distance_scale * closer

    return reward
