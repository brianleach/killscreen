"""Donkey Kong's rivet screen: the shortest way to take all the rivets, the rules that keep
Mario out of the gaps they leave, and a reward for following the way.

Costs are frames. All numbers were measured on MAME 0.289; x and y are Mario's RAM position.
"""

from __future__ import annotations

import heapq
from collections import Counter
from collections.abc import Iterator, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from killscreen.dkong_route import State, playing
from killscreen.near_death import NearDeathStarts

RIVET_SCREEN = 4
# The actions of games/dkong.toml, in its order.
MOVES = ("noop", "left", "right", "up", "down", "jump", "jump_left", "jump_right")

# Mario's y while standing on each floor, bottom floor first.
FLOOR_Y = (240, 200, 160, 120, 80)
# The x he can stand at; past the ends of the top three floors he falls to his death.
FLOOR_X = ((21, 234), (21, 234), (28, 226), (36, 218), (44, 210))
# x of the ladders up from each floor.
LADDERS = ((27, 123, 227), (35, 91, 163, 219), (43, 123, 211), (51, 83, 171, 203), ())
RIVET_X = (75, 179)
# Bit of each rivet in a mask of those left, which is also its number in the RAM records.
RIVET_BIT = {
    (floor, x): 2 * (4 - floor) + i for floor in range(1, 5) for i, x in enumerate(RIVET_X)
}
# Kong stands on the top floor. Touching him kills, from x 104 on one side and 152 on the other.
KONG = (100, 156)

STEP_COST, UP_COST, DOWN_COST = 1.5, 2.5, 2.0  # frames a pixel
FLOOR_HEIGHT = 40
GAP_COST = 150  # added for jumping a gap, on top of the walk
UNREACHABLE = 1e6

JUMP = 21  # pixels a jump carries
# How far from a gap a walk toward it turns into a jump. The way itself needs the small one, as
# two ladders stand 8 px from a rivet.
NARROW, WIDE = 8, 17
FIREBALLS = tuple(tuple(f"fireball_{i}_{part}" for part in ("status", "x", "y")) for i in range(5))

Style = tuple[str, int]


def on_rivets(state: State) -> bool:
    """Whether Mario can be moved on the rivet screen, with a rivet still to take."""
    return state["screen"] == RIVET_SCREEN and playing(state) and state["rivets_left"] > 0


def rivet_mask(state: State) -> int:
    return sum(1 << i for i in range(8) if state[f"rivet_{i}_present"])


def fireballs(state: State) -> list[tuple[int, int]]:
    return [(state[x], state[y]) for status, x, y in FIREBALLS if state[status]]


def floor_at(y: int) -> int:
    """The floor Mario stands on, or is over."""
    for floor in reversed(range(len(FLOOR_Y))):
        if FLOOR_Y[floor] >= y - 1:
            return floor
    return 0


def ladder_floors(y: int) -> tuple[int, int]:
    """The floors below and above a Mario on a ladder."""
    floor = floor_at(y)
    if floor and (floor == 4 or y >= FLOOR_Y[floor]):
        return floor - 1, floor
    return floor, floor + 1


def _walks(floor: int, x: int, mask: int) -> Iterator[tuple[str, float, int, int]]:
    """(way, cost, x, rivets left) of a step to each side. A spot a rivet stands on is stepped
    over, taking the rivet or jumping the gap."""
    low, high = FLOOR_X[floor]
    for way, side in (("left", -1), ("right", 1)):
        to, cost, left = x + side, STEP_COST, mask
        if floor and x in RIVET_X:
            left &= ~(1 << RIVET_BIT[floor, x])
        if floor and to in RIVET_X:
            bit = 1 << RIVET_BIT[floor, to]
            to += side
            cost = 2 * STEP_COST + (0 if mask & bit else GAP_COST)
            left = mask & ~bit
        if low <= to <= high and not (floor == 4 and KONG[0] < to < KONG[1]):
            yield way, cost, to, left


def _done(mask: int, goal: int | None) -> bool:
    return mask == 0 or (goal is not None and not mask >> goal & 1)


@cache
def _field(mask: int, goal: int | None) -> dict[tuple[int, int], float]:
    """Frames left from every (floor, x) with the rivets in `mask` in place, to take them all
    or, with `goal`, that one."""
    if _done(mask, goal):
        return {}
    back: dict[tuple[int, int], list[tuple[float, int, int]]] = {}
    heap: list[tuple[float, int, int]] = []
    for floor, (low, high) in enumerate(FLOOR_X):
        for x in range(low, high + 1):
            if floor and x in RIVET_X:
                continue
            for _, cost, to, left in _walks(floor, x, mask):
                if left == mask:
                    back.setdefault((floor, to), []).append((cost, floor, x))
                else:
                    rest = (
                        0 if _done(left, goal) else _field(left, goal).get((floor, to), UNREACHABLE)
                    )
                    heap.append((cost + rest, floor, x))
        for x in LADDERS[floor]:
            back.setdefault((floor + 1, x), []).append((FLOOR_HEIGHT * UP_COST, floor, x))
            back.setdefault((floor, x), []).append((FLOOR_HEIGHT * DOWN_COST, floor + 1, x))
    heapq.heapify(heap)
    best: dict[tuple[int, int], float] = {}
    while heap:
        cost, floor, x = heapq.heappop(heap)
        if (floor, x) in best:
            continue
        best[floor, x] = cost
        for more, from_floor, from_x in back.get((floor, x), ()):
            if (from_floor, from_x) not in best:
                heapq.heappush(heap, (cost + more, from_floor, from_x))
    return best


def floor_cost(floor: int, x: int, mask: int, goal: int | None = None) -> float:
    """Frames left for a Mario standing at `x` on `floor`."""
    if _done(mask, goal):
        return 0.0
    low, high = FLOOR_X[floor]
    x = min(max(x, low), high)
    if floor and x in RIVET_X:
        mask &= ~(1 << RIVET_BIT[floor, x])
        if _done(mask, goal):
            return 0.0
        field = _field(mask, goal)
        return min(field.get((floor, side), UNREACHABLE) for side in (x - 1, x + 1))
    return _field(mask, goal).get((floor, x), UNREACHABLE)


def ladder_costs(x: int, y: int, mask: int, goal: int | None = None) -> tuple[float, float]:
    """Frames left for a Mario on a ladder, if he goes down it and if he goes up."""
    low, high = ladder_floors(y)
    ladder = min(LADDERS[low], key=lambda at: abs(at - x))
    return (
        DOWN_COST * (FLOOR_Y[low] - y) + floor_cost(low, ladder, mask, goal),
        UP_COST * (y - FLOOR_Y[high]) + floor_cost(high, ladder, mask, goal),
    )


def frames_left(state: State) -> float:
    """Frames the shortest way still takes from wherever Mario is."""
    x, y, mask = state["mario_x"], state["mario_y"], rivet_mask(state)
    if state["mario_on_ladder"]:
        return min(ladder_costs(x, y, mask))
    return floor_cost(floor_at(y), x, mask)


def _with_hammer(floor: int, x: int, mask: int) -> str:
    """Mario can neither climb nor jump while he holds a hammer: walk over a rivet that is
    left on this stretch of floor, or stand in the middle of it."""
    low, high = FLOOR_X[floor]
    for at in RIVET_X if floor else ():
        if not mask >> RIVET_BIT[floor, at] & 1:
            low, high = (low, min(high, at)) if x < at else (max(low, at), high)
    rivets = [at for at in RIVET_X if floor and low < at < high]
    to = min(rivets, key=lambda at: abs(at - x)) if rivets else (low + high) // 2
    if abs(to - x) <= 4 and not rivets:
        return "noop"
    return "right" if to >= x else "left"


def next_move(state: State, goal: int | None = None) -> str:
    """The move that follows the shortest way, whatever the fireballs do."""
    x, y, mask = state["mario_x"], state["mario_y"], rivet_mask(state)
    if goal is not None and not mask >> goal & 1:
        goal = None
    if state["mario_on_ladder"]:
        down, up = ladder_costs(x, y, mask, goal)
        return "up" if up <= down else "down"
    if state["mario_jumping"]:
        return "noop"  # nothing steers him in the air, and he lands standing still
    floor = floor_at(y)
    if state["mario_hammer"]:
        return _with_hammer(floor, x, mask)
    low, high = FLOOR_X[floor]
    if x <= low:
        return "right"
    if x >= high:
        return "left"
    here = floor_cost(floor, x, mask, goal)
    up, down = LADDERS[floor], LADDERS[floor - 1] if floor else ()
    for ladders, to, way, cost in (
        (up, floor + 1, "up", UP_COST),
        (down, floor - 1, "down", DOWN_COST),
    ):
        for at in ladders:
            # A ladder takes hold from 3 px left of its middle to 4 px right.
            if -3 <= x - at <= 4:
                if FLOOR_HEIGHT * cost + floor_cost(to, at, mask, goal) <= here + 6:
                    return way
    costs = {
        way: cost + floor_cost(floor, to, left, goal)
        for way, cost, to, left in _walks(floor, x, mask)
    }
    if not costs:  # between Kong's feet
        return "noop"
    way = min(costs, key=costs.__getitem__)
    sign = 1 if way == "right" else -1
    gaps = [at for at in RIVET_X if floor and not mask >> RIVET_BIT[floor, at] & 1]

    def bound_for(at: int, rest: float) -> bool:
        """Whether the way walks from here to `at`, with `rest` left from there."""
        return abs(costs[way] - STEP_COST * abs(at - x) - rest) < 4

    # Walking up to a ladder 8 px from a drop can slide past it and off. A jump from 21 px
    # away lands on it, with ten steps in the air to let go of the stick.
    drops = gaps + ([high if sign > 0 else low] if floor >= 2 else [])
    for at in up + down:
        if 18 <= sign * (at - x) <= 24 and any(0 < sign * (drop - at) <= 10 for drop in drops):
            if bound_for(at, floor_cost(floor, at, mask, goal)):
                return "jump_" + way
    for at in gaps:
        # Only x == at itself is open.
        if 0 < sign * (at - x) <= WIDE:
            beyond = floor_cost(floor, at + sign, mask, goal)
            if bound_for(at, STEP_COST + GAP_COST + beyond):
                return "jump_" + way
    return way


def guard(move: str, state: State, before: State | None, last: str, margin: int) -> str:
    """The move, unless it leads into a gap, off the end of a floor or into Kong. `before` is
    the state a step ago, `last` the move the game was last given, and `margin` how near a gap
    a walk toward it becomes a jump."""
    if state["mario_on_ladder"] or state["mario_jumping"]:
        return move
    move = _kept_on(move, state, before, margin)
    # The game jumps when the button goes down, so one still held has to be let go first.
    return "noop" if move.startswith("jump") and last.startswith("jump") else move


def _kept_on(move: str, state: State, before: State | None, margin: int) -> str:
    if not move.endswith(("left", "right")):
        return move
    x, floor, hammer = state["mario_x"], floor_at(state["mario_y"]), state["mario_hammer"]
    way = "right" if move.endswith("right") else "left"
    sign = 1 if way == "right" else -1
    jump = move.startswith("jump") and not hammer
    low, high = FLOOR_X[floor]
    room = high - x if sign > 0 else x - low
    if floor >= 2 and room < (JUMP + 3 if jump else 6):
        return "noop"
    if floor == 4 and (sign > 0) == (x < 128):
        room = KONG[0] - x if x < 128 else x - KONG[1]
        if room < (JUMP + 6 if jump else 6):
            return "noop"
    if not floor:
        return move
    for at in RIVET_X:
        ahead = sign * (at - x)
        if state[f"rivet_{RIVET_BIT[floor, at]}_present"]:
            # Stepping off a rivet takes it, so turning back onto it is a fall.
            if ahead == 0 and before and sign * (before["mario_x"] - x) > 0:
                return "jump_" + way
        elif hammer:
            if 0 <= ahead <= NARROW:
                return "noop"
        elif 0 <= ahead <= margin or (jump and 0 <= ahead <= WIDE):
            return "jump_" + way
        elif jump and WIDE < ahead <= 32:
            return "noop"  # it would come down in the gap
    return move


def walk(state: State, before: State | None, style: Style, goal: int | None) -> str:
    """Next move of the shortest way, minding the fireballs as `style` says: ("on", 0) does not
    look at them, and "jump", "wait" and "flee" jump, stand off or run from one on this floor
    within so many pixels."""
    move = next_move(state, goal)
    how, reach = style
    if how == "on" or state["mario_jumping"]:
        return move
    x, y = state["mario_x"], state["mario_y"]
    if state["mario_on_ladder"]:
        for fire_x, fire_y in fireballs(state):
            if abs(fire_x - x) <= 24 and abs(fire_y - y) <= 40:
                if move == "up" and fire_y < y - 1:
                    return "down"
                if move == "down" and fire_y > y + 1:
                    return "up"
        return move
    if move.startswith("jump_"):
        land = x + (JUMP if move == "jump_right" else -JUMP)
        if any(abs(fx - land) <= 26 and -36 <= fy - y <= 14 for fx, fy in fireballs(state)):
            move = "noop"
    for status, fire_x, fire_y in FIREBALLS:
        away = state[fire_x] - x
        if not state[status] or abs(state[fire_y] - y) > 14 or abs(away) > reach:
            continue
        side, other = ("right", "left") if away >= 0 else ("left", "right")
        if how == "jump":
            was = abs(before[fire_x] - before["mario_x"]) if before and before[status] else None
            if was is None or abs(away) < was:
                # A jump on the spot comes down on the fireball: with no room to go over, run.
                over = _kept_on("jump_" + side, state, before, NARROW)
                return over if over != "noop" else other
        elif how == "flee":
            return other
        elif move.endswith(side):
            return "noop"
    return move


PLAIN: Style = ("jump", 26)


def plain_walk(state: State, before: State | None, last: str) -> str:
    """The shortest way with the guard rules and no search."""
    return guard(walk(state, before, PLAIN, None), state, before, last, NARROW)


WHOLE_SCREEN = 1500  # frames the way takes from the start, about


def _paid_distance(state: State) -> float:
    return min(frames_left(state), 4000.0)


def rivet_reward(before: State, state: State) -> tuple[float, bool]:
    """What a step from a state in play earned, and whether it ended the life or the screen:
    progress along the way, a lost life, or a clear, which also pays the way it cut short."""
    if state["rivets_left"] == 0 or state["level"] > before["level"]:
        return 10.0 + 10 * _paid_distance(before) / WHOLE_SCREEN, True
    if not on_rivets(state) or state["lives"] < before["lives"]:
        return -5.0, True
    return 10 * (_paid_distance(before) - _paid_distance(state)) / WHOLE_SCREEN, False


PROGRESS = 10  # frames of the way that count as getting further
# Steps without progress that are free, and the price of each after them. A game is cleared with
# waits of up to 100 steps in three of four lives, and a lost life costs 5.
FREE_WAIT, WAIT_COST = 80, 0.01


class Waited:
    """Counts the steps since Mario last got further on his way, in any part of the screen."""

    def __init__(self, state: State) -> None:
        self.rivets, self.best, self.steps = state["rivets_left"], frames_left(state), 0

    def observe(self, state: State) -> int:
        left = frames_left(state)
        # The way is the shortest for all the rivets left, so taking one can make it longer.
        if state["rivets_left"] != self.rivets or left < self.best - PROGRESS:
            self.rivets, self.best, self.steps = state["rivets_left"], left, 0
        elif not state["mario_hammer"]:  # he can neither climb nor jump with one
            self.steps += 1
        return self.steps


# States a training env keeps for each level and number of rivets left; the oldest goes first.
PARTLY_SLOTS = 6
# A group of starts is drawn by the share of its episodes that lost the life, which each one
# moves by NEWEST. A group never played counts as UNPLAYED, and none for less than FLOOR.
NEWEST, UNPLAYED, FLOOR = 0.1, 0.5, 0.1


class RivetScreen(NearDeathStarts):
    """The rivet screen alone, one life an episode, paid by `rivet_reward` less WAIT_COST for
    every step without progress after FREE_WAIT of them.

    An episode starts at one of the `arrivals` (state files from scripts/save_arrivals.py)
    after 0-30 frames, or, for a share `partly` of them, at a state this env saved when a
    rivet went. A further share `start_prob` starts just before a life was lost: half from the
    `starts` files, half from states this env saved LEADS steps before it lost a life itself.
    After a death the game plays on to its next life while it has one, except in these.

    The states of each kind but the env's own are drawn by group, the level and the rivets left:
    more often the more lives were lately lost from the group.
    """

    def __init__(
        self,
        env: gym.Env,
        *,
        arrivals: Sequence[Path],
        partly: float,
        starts: Sequence[Path],
        start_prob: float,
    ) -> None:
        super().__init__(env)
        self.partly, self.start_prob = partly, start_prob if starts else 0.0
        self.groups: dict[str, dict[tuple[int, int], list[str]]] = {
            "arrival": {},
            "start": {},
            "partly": {},
        }
        for kind, paths in (("arrival", arrivals), ("start", starts)):
            for i, path in enumerate(paths):
                name = f"{kind}{i}"
                env._bridge.add_state(name, path)
                env.reset(options={"state": name, "frames": 1})
                self.groups[kind].setdefault(self._place(), []).append(name)
        self.failing: dict[tuple[str, tuple[int, int]], float] = {}
        self.group: tuple[str, tuple[int, int]] | None = None
        self.saved: Counter[tuple[int, int]] = Counter()
        self.died = self.near_death = self.practice = False

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[Any, dict]:
        self._begin()
        if seed is not None:
            self.env.np_random, _ = gym.utils.seeding.np_random(seed)
        elif self.died and (start := self._next_life()):
            obs, info = start
            self.practice = False
            self.group = "arrival", self._place()
            return self._started(obs, info)
        self.died = False
        while True:
            obs, info = self.env.reset(options=self._start())
            if on_rivets(self.env.last_state):
                return self._started(obs, info)

    def _started(self, obs: Any, info: dict) -> tuple[Any, dict]:
        self.waited = Waited(self.env.last_state)
        return obs, info | {"cleared": 0, "practice_start": int(self.practice)}

    def _place(self) -> tuple[int, int]:
        state = self.env.last_state
        return state["level"], state["rivets_left"]

    def _draw(self, kind: str) -> str:
        rng, groups = self.env.np_random, self.groups[kind]
        places = list(groups)
        odds = np.array([max(self.failing.get((kind, at), UNPLAYED), FLOOR) for at in places])
        place = places[rng.choice(len(places), p=odds / odds.sum())]
        self.group = kind, place
        return groups[place][rng.integers(len(groups[place]))]

    def _start(self) -> dict[str, Any]:
        rng = self.env.np_random
        roll = rng.random()
        self.near_death = roll < self.start_prob
        self.practice = self.near_death or bool(
            self.saved and roll < self.start_prob + (1 - self.start_prob) * self.partly
        )
        if self.near_death:
            if self.own and rng.random() < 0.5:
                name, self.group = self._own_start(), None
            else:
                name = self._draw("start")
            return {"state": name, "frames": 1}
        if self.practice:
            return {"state": self._draw("partly"), "frames": 1}
        return {"state": self._draw("arrival"), "frames": 1 + int(rng.integers(31))}

    def _next_life(self) -> tuple[Any, dict] | None:
        for _ in range(1000):
            obs, _, terminated, _, info = self.env.step(0)
            if terminated:
                return None
            if on_rivets(self.env.last_state):
                self.died = False
                return obs, info
        raise RuntimeError(f"no new life after 1000 steps: {self.env.last_state}")

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict]:
        before = self.env.last_state
        # A start already near a death would only save states nearer to it.
        self._save(wanted=not self.near_death)
        obs, _, terminated, truncated, info = self.env.step(action)
        state = self.env.last_state
        reward, over = rivet_reward(before, state)
        lost = over and reward < 0
        if not over:
            reward -= WAIT_COST * (self.waited.observe(state) > FREE_WAIT)
            if state["rivets_left"] < before["rivets_left"]:
                level, left = place = self._place()
                name = f"partly{level}_{left}_{self.saved[place] % PARTLY_SLOTS}"
                self.env._bridge.save_state(name)
                if self.saved[place] < PARTLY_SLOTS:
                    self.groups["partly"].setdefault(place, []).append(name)
                self.saved[place] += 1
        elif lost:
            self._keep()
        if over and self.group:
            rate = self.failing.get(self.group, UNPLAYED)
            self.failing[self.group] = rate + NEWEST * (lost - rate)
        self.died = lost and not terminated and not self.near_death
        info = info | {"cleared": int(over and not lost), "practice_start": int(self.practice)}
        return obs, reward, over or terminated, truncated, info
