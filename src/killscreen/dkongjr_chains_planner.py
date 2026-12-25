"""Pick Junior's next move on the chains by playing plans ahead in MAME.

Like killscreen.dkong_planner. A plan is a place to push keys from first, or none, and a
few whole moves, after which the shortest way is climbed. The guard of
killscreen.dkongjr_chains_route holds for all of it.
"""

from __future__ import annotations

import random

from killscreen.dkong_planner import RANDOM
from killscreen.dkongjr_chains_route import (
    BIRDS,
    LAST_PLACE,
    SNAPJAWS,
    State,
    dodge,
    frames_left,
    guard,
    keys,
    next_move,
    next_stand,
    on_chains,
    place,
    shift,
    stands,
)
from killscreen.dkongjr_start import PLAYING
from killscreen.env import KillscreenEnv

ROOT = "planner"
HORIZON = 45
REPLAN_EVERY = 4
KEEP = 4
RETRIES = 3
# The plain way is taken without a search if every try of it lived and gained this many frames.
QUICK = 0.5 * 4 * HORIZON
DEATH = 4000.0

WALK = "walk"
PRESSES = (WALK, "noop", "noop", "up", "down", "down")

# The one-byte fields a try needs. Reading the whole state every step is slower.
FIELDS = ("junior_alive", "junior_x", "junior_y", "junior_faces_right", "junior_on_vine")
FIELDS += ("junior_jumping", "step", "screen", "level", "difficulty", "lives", "keys_left")
FIELDS += tuple(f"block_{i}_y" for i in range(6))
FIELDS += tuple(key for enemy in (*SNAPJAWS, *BIRDS) for key in enemy)

# A step of a plan: the shortest way, a press, or the place on the chains to be at.
Step = str | int
Plan = tuple[int | None, list[Step]]


def plan_move(plan: Plan, state: State, last: str) -> str:
    goal, steps = plan
    step = steps[0] if steps else WALK
    if step == WALK or (isinstance(step, int) and not state["junior_on_vine"]):
        stand = goal if goal in stands(keys(state)) else next_stand(state)
        return dodge(guard(next_move(state, stand, last), state), state)
    if isinstance(step, int):
        at = place(state)
        return "noop" if at == step else guard(shift(at, step), state)
    return guard(step, state)


class ChainsPlanner:
    """Plans for one env. Call `choose` before each step, while Junior is in play. With
    `sees_luck` off each try writes a random number of its own, where the game's would tell it
    which chains the snapjaws will take."""

    def __init__(
        self, env: KillscreenEnv, *, seed: int, plans: int = 20, sees_luck: bool = True
    ) -> None:
        self.env, self.game = env, env.game
        self.rng = random.Random(seed)
        self.plans = plans
        self.sees_luck = sees_luck
        self.index = {a.name: i for i, a in enumerate(self.game.actions)}
        self.reads = [spec for key in FIELDS for spec in self.game.ram[key].read_specs()]
        self.forget()

    def forget(self) -> None:
        """Drop the plan, when a life ends."""
        self.plan: Plan = (None, [])
        self.age = 0
        # What each first move was worth, for the choice just made; None between plans.
        self.scores: dict[str, float] | None = None

    def choose(self, last_action: int) -> int:
        """Action to hold next; `last_action` is the one the env last ran."""
        state = self.env.last_state
        if not on_chains(state):
            raise ValueError("the planner only knows the chains, with Junior in play")
        last = self.game.actions[last_action].name
        self.scores = None
        if self.age % REPLAN_EVERY == 0:
            self.plan = self._plan(state, last)
        move = plan_move(self.plan, state, last)
        self.plan = (self.plan[0], self.plan[1][1:])
        self.age += 1
        return self.index[move]

    def _plan(self, state: State, last: str) -> Plan:
        self.env._bridge.save_state(ROOT)
        plain: Plan = (None, [])
        values = [self._play(plain, last, state) for _ in range(RETRIES + 1)]
        worth = [(sum(values) / len(values), plain)]
        if min(values) < QUICK:
            worth = self._search(state, last, (plain, values))
        self._rewind(last)
        self.scores = {}
        for value, plan in worth:
            move = plan_move(plan, state, last)
            self.scores[move] = max(value, self.scores.get(move, value))
        return max(worth, key=lambda w: w[0])[1]

    def _search(
        self, state: State, last: str, plain: tuple[Plan, list[float]]
    ) -> list[tuple[float, Plan]]:
        """The best plans with their mean worth. The field is halved twice: every plan gets one
        try, the better ones three, and the best all."""
        plans = [self.plan] + [self._draw(state) for _ in range(self.plans)]
        tries = [plain] + [(plan, [self._play(plan, last, state)]) for plan in plans]
        for keep, times in ((2 * KEEP, RETRIES), (KEEP, RETRIES + 1)):
            tries.sort(key=lambda t: sum(t[1]) / len(t[1]), reverse=True)
            tries = tries[:keep]
            for plan, values in tries:
                values += [self._play(plan, last, state) for _ in range(times - len(values))]
        return [(sum(values) / len(values), plan) for plan, values in tries]

    def _draw(self, state: State) -> Plan:
        steps: list[Step] = []
        at = place(state)
        for _ in range(self.rng.randint(0, 3)):
            step: Step = self.rng.choice(PRESSES)
            if self.rng.random() < 0.4:
                at = min(max(at + self.rng.randint(-4, 4), 1), LAST_PLACE - 1)
                step = at
            steps += [step] * self.rng.randint(1, 15)
        goal = self.rng.choice(stands(keys(state))) if self.rng.random() < 0.5 else None
        return goal, steps

    def _rewind(self, last: str) -> None:
        """Back to the saved state. A load runs one frame with the input left held:
        hold the live game's last action, not the end of some other try."""
        bridge = self.env._bridge
        bridge.step(self.game.action_input_string(last), 1, pixels=False)
        bridge.load_state(ROOT)

    def _play(self, plan: Plan, last: str, start: State) -> float:
        """Play a plan from the saved state and score it: the frames it gained, and alive."""
        env, (goal, steps) = self.env, plan
        self._rewind(last)
        if not self.sees_luck:
            env._bridge.write({RANDOM: self.rng.randrange(256)})
        state, left = start, frames_left(start)
        for step in range(HORIZON):
            move = plan_move((goal, steps[step:]), state, last)
            if self.rng.random() >= env.sticky_action_prob:
                last = move
            values, _, _ = env._bridge.step(
                self.game.action_input_string(last), env.frame_skip, reads=self.reads, pixels=False
            )
            state = dict(zip(FIELDS, values, strict=True))
            if state["step"] != PLAYING or not state["junior_alive"]:
                if state["keys_left"] == 0 and state["lives"] == start["lives"]:
                    return DEATH - 4 * step
                return 4.0 * step - DEATH
            if state["keys_left"] == 0:
                return DEATH - 4 * step
        return left - frames_left(state)
