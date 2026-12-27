"""The maze_turns_plus view with head-fake values appended.

For each way out of Pac-Man's tile, a head fake goes one tile that way, turns back, and returns
to the tile he started on. The first new value says whether that out-and-back lives; the second
is the chance to live the 24-tile run that follows it in the reversed direction, taking the best
way at every tile when some turns are missed. The book's head fake is a quick reversal to make
Pinky and Inky turn away, so the continuation is valued after the reversal, not before it.
"""

from __future__ import annotations

import numpy as np

from killscreen.game import GameDef
from killscreen.pacman_ahead import (
    FRIGHTENED,
    LEFT,
    OF_VIEW,
    RIGHT,
    SPEEDS,
    VIEW_ORDER,
    _along,
    _from_level,
    phase_ends,
)
from killscreen.pacman_turns import OFF_SCREEN, PERCENT, Ghosts
from killscreen.pacman_turns_plus import TurnsPlusView, turns_plus_feature_count
from killscreen.text import tile_position

FAKE = 8  # for each way: alive, chance


def turns_fake_feature_count(game: GameDef) -> int:
    return turns_plus_feature_count(game) + FAKE


class TurnsFakeView(TurnsPlusView):
    """`maze_turns_plus` and, for up, down, left and right, whether an out-and-back head fake
    lives and the chance to live the run that follows it."""

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        base = super().observe(state, vram)
        return np.concatenate([base, self._head_fakes(state, vram)])

    def _head_fakes(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        out_values = np.zeros(FAKE, dtype=np.float32)
        if state["level_substate"] != 3 or state["death_flag"] or not state["dots_remaining"]:
            return out_values
        spec = self.game.text
        assert spec is not None
        level = state["level"]
        speeds, ends = _from_level(SPEEDS, level), phase_ends(level)
        tiles = np.frombuffer(vram, dtype=np.uint8)[self.cells]
        energizers = tiles == spec.energizer_tile
        dots = (tiles == spec.dot_tile) | energizers
        x, y = state["pacman_x"], state["pacman_y"]
        start = self._tile(tile_position(self.game, x, y))
        facing = OF_VIEW[self.facing["pacman"]]
        first = np.empty(4)
        for to in range(4):
            if facing >= 0 and to % 2 == facing % 2:
                first[to] = 8 - 8 * _along(to, x, y)
            else:  # he has to reach the middle of the tile before he can turn
                first[to] = 4 + abs((x if to % 2 == 0 else y) % 8 - 4)
            if self.mouth[start] and to in (LEFT, RIGHT):
                first[to] = self._through_tunnel(start, to, x)
        first = first / (PERCENT * speeds[0])
        tile_frames = 8 / (speeds[0] * PERCENT)
        scared = FRIGHTENED[min(level, len(FRIGHTENED) - 1)] * 60
        ghosts0, out = self._ghosts(state, start, max(facing, 0))
        clock0 = np.array([float(state["mode_timer"])])
        left0 = float(state["dots_remaining"])
        for way in range(4):
            ahead = int(self.ways[start, way])
            if ahead < 0:
                continue
            ghosts = Ghosts(*(np.copy(of) for of in ghosts0))
            met, clock = self._advance(
                ghosts,
                out,
                np.array([first[way]]),
                np.array([start]),
                np.array([ahead]),
                self.aims[[start * 4 + way]],
                clock0,
                np.array([left0]),
                speeds,
                ends,
            )
            if met[0]:
                continue
            food_ahead = int(dots[ahead])
            left = left0 - food_ahead
            if energizers[ahead]:
                ghosts.calm[0, out] = scared
            back = (way + 2) % 4
            pause_ahead = food_ahead + 2 * int(energizers[ahead])
            wide = self.mouth[ahead] and self.mouth[start]
            back_frames = tile_frames * (OFF_SCREEN / 8 if wide else 1.0)
            met, clock = self._advance(
                ghosts,
                out,
                np.array([back_frames + pause_ahead]),
                np.array([ahead]),
                np.array([start]),
                self.aims[[ahead * 4 + back]],
                clock,
                np.array([left]),
                speeds,
                ends,
            )
            if met[0]:
                continue
            dots2 = dots.copy()
            if food_ahead:
                dots2[ahead] = False
            tree = self._tree(start, back)
            food = dots2[tree.runs.tile] & tree.runs.fresh
            first_cont = np.zeros(4)
            first_cont[back] = tile_frames
            alive = self._play_from(
                state, tree, first_cont, ghosts, out, food, energizers, float(clock[0]), left
            )
            chance = self._chances(tree, alive)
            slot = VIEW_ORDER.index(way) * 2
            out_values[slot] = 1.0
            out_values[slot + 1] = float(chance[0]) if len(chance) else 0.0
        return out_values

    def _play_from(
        self,
        state: dict[str, int],
        tree,
        first: np.ndarray,
        ghosts: Ghosts,
        out: np.ndarray,
        food: np.ndarray,
        energizers: np.ndarray,
        clock: float,
        left: float,
    ) -> np.ndarray:
        """Which parts of the tree's runs he gets to the end of alive, starting from `ghosts`."""
        runs, level = tree.runs, state["level"]
        speeds, ends = _from_level(SPEEDS, level), phase_ends(level)
        energizer = energizers[runs.tile] & food
        pause = food + 2 * energizer
        tile_frames = 8 / (speeds[0] * PERCENT)
        wide = self.mouth[tree.origin] & self.mouth[runs.tile]
        steps = np.where(wide, tile_frames * OFF_SCREEN / 8, tile_frames)
        aims = self.aims[tree.origin * 4 + runs.way]
        clock = np.array([float(clock)])
        left = np.array([float(left)])
        scared = FRIGHTENED[min(level, len(FRIGHTENED) - 1)] * 60
        alive = np.zeros(len(runs.tile), dtype=bool)
        so_far = np.ones(1, dtype=bool)
        spent, last = first[runs.begun[runs.steps[0]]], None
        for part in runs.steps:
            parent = runs.parent[part]
            if last is not None:
                spent = steps[part] + pause[last][parent]
            ghosts = Ghosts(*(of.take(parent, axis=0) for of in ghosts))
            clock, left = clock[parent], left[parent]
            met, clock = self._advance(
                ghosts,
                out,
                spent,
                tree.origin[part],
                runs.tile[part],
                aims[part],
                clock,
                left,
                speeds,
                ends,
            )
            so_far = so_far[parent] & ~met
            if not so_far.any():
                break
            alive[part] = so_far
            left = left - food[part]
            ghosts.calm[energizer[part][:, None] & out] = scared
            last = part
        return alive
