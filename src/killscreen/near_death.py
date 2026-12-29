"""Training episodes that start just before the env itself lost a life."""

from __future__ import annotations

import shutil
from collections import deque
from pathlib import Path

import gymnasium as gym


class NearDeathStarts(gym.Wrapper):
    """Saves the machine every SAVE_EVERY steps of a life and, when the life is lost, keeps one
    of the states from LEADS steps before, the last KEPT of them.

    Subclasses call `_begin` in a reset, `_save` before each step and `_keep` when a life is
    lost, and start an episode from the state that `_own_start` names."""

    LEADS = (15, 60)
    KEPT = 40
    SAVE_EVERY = 5

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.own = 0
        self._begin()

    def _begin(self) -> None:
        self.steps = 0
        # Steps and slots of the states saved in this life.
        self.ring: deque[tuple[int, int]] = deque(maxlen=self.LEADS[1] // self.SAVE_EVERY + 1)

    def _save(self, *, wanted: bool) -> None:
        if wanted and self.steps % self.SAVE_EVERY == 0:
            slot = self.steps // self.SAVE_EVERY % self.ring.maxlen
            self.env._bridge.save_state(f"ring{slot}")
            self.ring.append((self.steps, slot))
        self.steps += 1

    def _keep(self) -> None:
        near, far = self.LEADS
        slots = [slot for step, slot in self.ring if near <= self.steps - 1 - step <= far]
        self.ring.clear()
        if slots:
            path = self.env._bridge._state_path
            slot = slots[self.env.np_random.integers(len(slots))]
            source = path(f"ring{slot}")
            target = path(f"own{self.own % self.KEPT}")
            shutil.copyfile(source, target)
            source_board = Path(str(source) + ".board.json")
            if source_board.exists():
                shutil.copyfile(source_board, Path(str(target) + ".board.json"))
            self.own += 1

    def _own_start(self) -> str:
        return f"own{self.env.np_random.integers(min(self.own, self.KEPT))}"
