"""Pick Q*bert's next hop by searching ahead on paper, then playing the best plan in MAME.

Nothing but Coily depends on what Q*bert does, so one try from a saved state shows where
the other enemies will be, and Coily's hops follow a rule (qbert_route.coily_hop). Two
searches on paper use both: a beam search over hops for the plans that finish the most
cubes, and the chance of living through the next few hops when sticky actions make some
of them late. The best plan is then played from the saved state, as in dkong_planner but
without sticky actions. If he dies, or the try shows something that makes another plan
look better, the search runs again.

It needs an env with until_ready=True: one choice for each time Q*bert can hop.
"""

from __future__ import annotations

from typing import NamedTuple

from killscreen.env import KillscreenEnv
from killscreen.qbert_route import (
    COILY,
    COLORS,
    CUBES,
    DISCS,
    DISTANCE,
    GREEN_BALL,
    HOPS,
    MOVES,
    NUMBER,
    ROWS,
    SLICK_OR_SAM,
    SLOTS,
    TARGET,
    Cube,
    State,
    coily_hop,
    cube_at,
    discs,
    landings_needed,
    parts,
    rule,
    spot,
)

ROOT = "planner"
WAIT = "noop"
# Frames in the air, and from one hop to the next. Coily stands for 17 frames between hops;
# his time in the air is a setting of the round, 20 to 28 in the ones seen.
AIR, HOP = 25, 35
COILY_STANDS, COILY_HOP = 17, 41
# Height gained by each frame of a hop, up and down the pyramid.
RISE = (0, 4, 6, 9, 12, 14, 17, 19, 20, 22, 24, 25, 26, 27, 28, 28, 29, 29, 29, 29, 29, 28, 27)
RISE += (27, 25, 24)
DROP = (0, 1, 2, 3, 4, 4, 5, 5, 5, 5, 4, 4, 3, 2, 1, 0, -2, -4, -6, -8, -10, -12, -15, -18, -21)
DROP += (-24,)
# Two sprites this close touch. In play he died within 3 pixels each way.
TOUCH_X, TOUCH_Y = 4, 5
FRIENDLY = (*GREEN_BALL, *SLICK_OR_SAM)

DEPTH = 10
BEAM = 100
# Steps of a plan played in MAME: up to the first landing after the first number, and never
# more than the second (a disc ride takes about 60).
PLAY_STEPS, MOST_STEPS = 50, 120
TRIES = 8
# Steps for which a new round stands still before it starts.
OPENING = 4
# A plan that came through a try is not tried again while this many steps of it are left.
PROVEN_STEPS = 27
WAIT_STEPS = 3
# How far ahead the chance of living is worked out, and what a life is worth.
LIVE_STEPS = 36
LIFE = 300.0
# What a landing loses for each step it is put off. Without it every plan puts it off again.
LATE = 0.1
# What a disc is worth: it costs a disc and the time of the ride, but Coily leaps to his
# death after a Q*bert he is this many hops from.
DISC, DISC_WITH_COILY, COILY_FOLLOWS = -30.0, 100.0, 3
# What staying with a plan gains.
STAY = 4.0
# What it costs to end a plan this many hops from Coily.
COILY_NEAR = {0: 12.0, 1: 10.0, 2: 3.0}
CLEARED = 300.0

# One of these moves at every step, except while the game pauses.
CLOCKS = ("spawn_timer", "freeze_timer")
FIELDS = (*CLOCKS, "lives", "level", "qbert_row", "qbert_col", "qbert_timer", "qbert_off")
FIELDS += ("on_disc", "intro", "frozen", "coily", "enemy_0_timer", "enemy_0_row", "enemy_0_col")
FIELDS += ("color_start", "color_other", "color_target", *COLORS, *DISCS)
FIELDS += tuple(key for slot in SLOTS for key in slot[:4])

Spot = tuple[float, float]
# Harmful and friendly sprites at one step, by slot.
Seen = tuple[dict[int, Spot], dict[int, Spot]]


class Snake(NamedTuple):
    """Coily: the cube he is on or hopping to, the one before, and the frame he leaves it."""

    at: Cube
    before: Cube
    leaves: int


class Node(NamedTuple):
    value: float
    paid: float
    at: int
    parts: tuple[int, ...]
    step: int
    snake: Snake | None
    moves: tuple[str, ...]


Moves = tuple[str, ...]


def paused(before: State, state: State) -> bool:
    """The game has stopped between two steps: after a death, or a cleared round."""
    still = all(before[key] == state[key] for key in CLOCKS)
    return still and not state["on_disc"] and not state["qbert_off"]


def _same(a: Moves, b: Moves) -> bool:
    """One plan goes on from the other."""
    short = min(len(a), len(b))
    return short > 0 and a[:short] == b[:short]


def in_air(start: Cube, end: Cube, frame: int, air: int = AIR) -> Spot:
    """Where a sprite is `frame` frames into a hop that takes `air`."""
    if frame >= air or start == end:
        return spot(end)
    x, y = spot(start)
    side = 16 if (end[0] > start[0]) == (end[1] == start[1]) else -16
    height = DROP if end[0] > start[0] else RISE
    return x + side * frame / air, y + height[max(frame, 0) * AIR // air]


def touch(a: Spot, a_next: Spot, b: Spot, b_next: Spot) -> bool:
    """Whether two sprites meet on the way from one step to the next."""
    x, y = a_next[0] - b_next[0], a_next[1] - b_next[1]
    if abs(x) > 40 or abs(y) > 40:
        return False
    before_x, before_y = a[0] - b[0], a[1] - b[1]
    if abs(before_x) > 40 or abs(before_y) > 40:  # one of them has only just turned up
        before_x, before_y = x, y
    return any(
        abs(before_x + (x - before_x) * part) <= TOUCH_X
        and abs(before_y + (y - before_y) * part) <= TOUCH_Y
        for part in (0.25, 0.5, 0.75, 1.0)
    )


def snake_in(state: State, hop: int = COILY_HOP) -> Snake | None:
    """Coily, if he is out; `hop` is how long his hops take."""
    if state["coily"] != 2 or not state["enemy_0_active"] or state["enemy_0_kind"] not in COILY:
        return None
    cube = (state["enemy_0_row"], state["enemy_0_col"])
    if cube not in NUMBER:
        return None
    if state["enemy_0_timer"] >= 16:
        return Snake(cube, cube, state["enemy_0_timer"] - 16)
    # The timer stands still in the air: his place tells how far he is, and where he came from.
    x, y = state["enemy_0_x"], state["enemy_0_y"]
    air = hop - COILY_STANDS
    found = []
    for other in HOPS[NUMBER[cube]].values():
        for frame in range(0, air, 2):
            there = in_air(CUBES[other], cube, frame, air)
            found.append((abs(there[0] - x) + abs(there[1] - y), CUBES[other], frame))
    _, before, frame = min(found)
    return Snake(cube, before, hop - frame)


def seen(state: State) -> Seen:
    """Everything on the pyramid but Coily, whose hops are worked out."""
    first = 1 if snake_in(state) else 0
    harmful: dict[int, Spot] = {}
    friendly: dict[int, Spot] = {}
    for slot, (active, kind, x, y, *_) in enumerate(SLOTS[first:], start=first):
        if state[active]:
            (friendly if state[kind] in FRIENDLY else harmful)[slot] = state[x], state[y]
    return harmful, friendly


def worth(
    at: int, cubes: tuple[int, ...], after: tuple[int, int, int], snake: Cube | None
) -> float:
    """How good a place this is: few landings left, one of them close, Coily far. To land on
    the cube he stands on takes two hops."""
    need = landings_needed(after)
    left = sum(need[part] for part in cubes)
    if not left:
        return CLEARED
    value = -10.0 * left
    value -= 2.0 * min(DISTANCE[at][i] or 2 for i, part in enumerate(cubes) if need[part])
    if snake in NUMBER:
        value -= COILY_NEAR.get(DISTANCE[at][NUMBER[snake]], 0)
    return value


class QbertPlanner:
    """Plans for one env. Call `choose` before each step."""

    def __init__(self, env: KillscreenEnv) -> None:
        if not env.until_ready:
            raise ValueError("the planner needs an env with until_ready=True")
        self.env, self.game = env, env.game
        self.index = {a.name: i for i, a in enumerate(self.game.actions)}
        self.specs = [spec for key in FIELDS for spec in self.game.ram[key].read_specs()]
        self.forget()

    def forget(self) -> None:
        """Drop everything, when a game starts."""
        self.before: State | None = None
        self._start_over()
        # What each first move was worth, for the choice just made; None without one.
        self.scores: dict[str, float] | None = None

    def _start_over(self) -> None:
        self.frame = 0
        # What is on the pyramid at each frame, as far as tries have shown.
        self.sights: dict[int, Seen] = {}
        # The plan being followed, and the frame up to which a try came through.
        self.moves: Moves = ()
        self.moved = False
        self.proven = 0
        self.coily_hop = COILY_HOP
        # A frame at which Coily leaves a cube; his hops keep time whatever Q*bert does.
        self.coily_beat: int | None = None
        # Where Coily hatches and the frame he first leaves, once a try has shown it.
        self.hatched: tuple[Cube, int] | None = None

    def choose(self, last_action: int) -> int:
        """Action for the next step; `last_action` is the one the env last ran."""
        state = self.env.last_state
        self.scores = None
        before, self.before = self.before, state
        self.frame += len(self.env.step_states) * self.env.frame_skip
        if before and (paused(before, state) or before["level"] != state["level"]):
            self._start_over()
        if before and paused(before, state):  # a death is playing out
            return self.index[WAIT]
        if before and cube_at(before) == cube_at(state) and self.moved:
            self.proven = 0  # the hop is late, so the try no longer fits
        self.moves = self._plan(state, self.game.actions[last_action].name)
        move, self.moves = self.moves[0], self.moves[1:]
        self.moved = move != WAIT
        return self.index[move]

    def _plan(self, state: State, last: str) -> Moves:
        self.scores = {}
        skip = self.env.frame_skip
        came_through: dict[Moves, int] = {}
        if self.moves and self.proven - self.frame >= PROVEN_STEPS * skip:
            came_through[self.moves] = self.proven
        # What had been played when he died, and the steps that took.
        died: dict[Moves, int] = {}
        saved = False
        chosen: Moves | None = None
        for _ in range(TRIES):
            found = self._search(state, died)
            self.scores = {moves[0]: value for value, moves in reversed(found)}
            if not found:
                if not came_through:
                    # No way out on paper, which can be wrong: play what has not been tried.
                    moves = [m for m in HOPS[NUMBER[cube_at(state)]] if (m,) not in died]
                    found = [(0.0, (move,)) for move in moves]
                if not found:
                    break
            plan = found[0][1]
            known = next((m for m in came_through if _same(m, plan)), None)
            if known is not None:
                chosen, self.proven = plan, came_through[known]
                break
            if not saved:
                self.env._bridge.save_state(ROOT)
                saved = True
            steps, alive, played = self._play(plan, last, state)
            if alive:
                came_through[plan] = self.frame + 1 + steps * skip
            else:
                died[plan[: max(played, 1)]] = steps
        if chosen is None and came_through:
            chosen, self.proven = next(reversed(came_through.items()))
        elif chosen is None:
            chosen, self.proven = max(died, key=died.__getitem__, default=(WAIT,)), 0
        if saved:
            self._rewind(last)
            self.frame += 1
        return chosen

    # -- on paper ----------------------------------------------------------

    def _sight(self, frame: int) -> Seen:
        for off in (0, -1, 1, -2, 2):
            if frame + off in self.sights:
                return self.sights[frame + off]
        return {}, {}

    def _search(self, state: State, died: dict[Moves, int]) -> list[tuple[float, Moves]]:
        """(value, plan) of the best plan for each first move, best first."""
        skip = self.env.frame_skip
        after, rides, sticky = rule(state), set(discs(state)), self.env.sticky_action_prob
        need, hop_steps = landings_needed(after), -(-HOP // skip)
        now, period = self.frame + 1, self.coily_hop
        sights = [self._sight(now + k * skip) for k in range((DEPTH + 1) * hop_steps + 3)]
        paths: dict[tuple[int, int], list[Spot]] = {}
        hits: dict[tuple[int, int, int, int], tuple[bool, int]] = {}
        chases: dict[tuple, tuple[bool, Snake | None]] = {}
        chances: dict[tuple[int, int, Snake | None], float] = {}

        def path(a: int, b: int) -> list[Spot]:
            if (a, b) not in paths:
                paths[a, b] = [in_air(CUBES[a], CUBES[b], k * skip) for k in range(hop_steps + 1)]
            return paths[a, b]

        def meets(a: int, b: int, step: int, steps: int) -> tuple[bool, int]:
            """Whether hopping from a to b (or waiting) at `step` meets an enemy, and friends."""
            key = (a, b, step, steps)
            if key not in hits:
                dead, caught, way = False, 0, path(a, b)
                for k in range(1, steps + 1):
                    past, present = sights[step + k - 1], sights[step + k]
                    dead = dead or any(
                        touch(way[k - 1], way[k], past[0].get(slot, there), there)
                        for slot, there in present[0].items()
                    )
                    caught = max(
                        caught,
                        sum(
                            touch(way[k - 1], way[k], past[1].get(slot, there), there)
                            for slot, there in present[1].items()
                        ),
                    )
                hits[key] = dead, caught
            return hits[key]

        def chase(
            snake: Snake | None, a: int, b: int, step: int, steps: int
        ) -> tuple[bool, Snake | None]:
            """Whether Coily gets him meanwhile, and Coily afterwards."""
            if snake is None:
                return False, None
            key = (snake, a, b, step, steps)
            if key not in chases:
                dead, coily, way, begin = False, snake, path(a, b), step * skip
                air = period - COILY_STANDS
                past = in_air(coily.before, coily.at, begin - coily.leaves + period, air)
                for k in range(1, steps + 1):
                    frame = begin + k * skip
                    if frame > coily.leaves:
                        prey = CUBES[b if coily.leaves - begin > AIR else a]
                        to = coily_hop(coily.at, prey)
                        if to not in NUMBER:
                            to = coily.at
                        coily = Snake(to, coily.at, coily.leaves + period)
                    there = in_air(coily.before, coily.at, frame - coily.leaves + period, air)
                    dead = dead or touch(way[k - 1], way[k], past, there)
                    past = there
                chases[key] = dead, coily
            return chases[key]

        def lives(at: int, step: int, snake: Snake | None) -> float:
            """The chance of living up to LIVE_STEPS with the best moves from here."""
            if step >= LIVE_STEPS:
                return 1.0
            key = (at, step, snake)
            if key not in chances:
                stay = after_move(at, at, step, snake, 1)
                best = stay
                for to in HOPS[at].values():
                    if best >= 1.0:
                        break
                    gone = after_move(at, to, step, snake, hop_steps)
                    best = max(best, (1 - sticky) * gone + sticky * stay)
                if any(ride[0] == at for ride in rides):
                    best = max(best, 1 - sticky + sticky * stay)
                chances[key] = best
            return chances[key]

        def after_move(at: int, to: int, step: int, snake: Snake | None, steps: int) -> float:
            if meets(at, to, step, steps)[0]:
                return 0.0
            dead, snake = chase(snake, at, to, step, steps)
            return 0.0 if dead else lives(to, step + steps, snake)

        snake = snake_in(state, period)
        if snake and state["enemy_0_timer"] < 16 and self.coily_beat is not None:
            snake = snake._replace(leaves=(self.coily_beat - now - 17) % period + 17)
        if snake is None and self.hatched and self.hatched[1] > now:
            # He stands there as a ball until then.
            cube, leaves = self.hatched
            snake = Snake(cube, cube, leaves - now)
        start, snake_now = NUMBER[cube_at(state)], snake
        cubes = parts(state)
        value = worth(start, cubes, after, snake.at if snake else None)
        beam = [Node(value, 0.0, start, cubes, 0, snake, ())]
        ends: list[Node] = []
        for _ in range(DEPTH):
            grown: dict[tuple, Node] = {}
            for node in beam:
                for move in (*MOVES, WAIT):
                    held = (WAIT,) * WAIT_STEPS if move == WAIT else (move,)
                    moves = (*node.moves, *held)
                    if any(moves[: len(d)] == d for d in died):
                        continue
                    if (node.at, move) in rides:
                        far = DISTANCE[node.at][NUMBER[node.snake.at]] if node.snake else ROWS
                        value = node.value + (DISC_WITH_COILY if far <= COILY_FOLLOWS else DISC)
                        ends.append(node._replace(value=value, moves=moves))
                        continue
                    to = node.at if move == WAIT else HOPS[node.at].get(move)
                    if to is None:
                        continue
                    steps = WAIT_STEPS if move == WAIT else hop_steps
                    dead, caught = meets(node.at, to, node.step, steps)
                    if dead:
                        continue
                    dead, snake = chase(node.snake, node.at, to, node.step, steps)
                    if dead:
                        continue
                    cubes, step = node.parts, node.step + steps
                    paid = node.paid + 5.0 * caught
                    if move != WAIT:
                        changed = after[cubes[to]]
                        paid -= LATE * step * (need[cubes[to]] - need[changed])
                        cubes = (*cubes[:to], changed, *cubes[to + 1 :])
                    value = paid + worth(to, cubes, after, snake.at if snake else None)
                    value += STAY * _same(self.moves, moves)
                    new = Node(value, paid, to, cubes, step, snake, moves)
                    key = (to, cubes, step, snake, move if not node.moves else moves[0])
                    if key not in grown or grown[key].value < value:
                        grown[key] = new
            beam = sorted(grown.values(), key=lambda n: n.value, reverse=True)
            ends += [n for n in beam if n.parts.count(TARGET) == len(CUBES)]
            beam = [n for n in beam if n.parts.count(TARGET) < len(CUBES)][:BEAM]
            if not beam:
                break
        found: dict[str, tuple[float, Moves]] = {}
        for node in sorted(ends + beam, key=lambda n: n.value, reverse=True):
            if node.moves:
                found.setdefault(node.moves[0], (node.value, node.moves))
        stay = after_move(start, start, 0, snake_now, 1)
        ranked = []
        for move, (value, moves) in found.items():
            chance = stay
            if move != WAIT:
                to = HOPS[start].get(move)
                gone = after_move(start, to, 0, snake_now, hop_steps) if to is not None else 1.0
                chance = (1 - sticky) * gone + sticky * stay
            ranked.append((value + LIFE * chance, moves))
        return sorted(ranked, reverse=True)

    # -- in MAME -----------------------------------------------------------

    def _rewind(self, last: str) -> None:
        """Back to the saved state. A load runs one frame with the input left held:
        hold the live game's last action, not the end of some other try."""
        bridge = self.env._bridge
        bridge.step(self.game.action_input_string(last), 1, pixels=False)
        bridge.load_state(ROOT)

    def _play(self, moves: Moves, last: str, start: State) -> tuple[int, bool, int]:
        """Play a plan from the saved state, noting what is on the pyramid. Returns the
        steps played, whether Q*bert came through, and how many of the moves were made."""
        env = self.env
        self._rewind(last)
        state, queue, left = start, list(moves), None
        for step in range(MOST_STEPS):
            move = WAIT
            if self.game.is_ready(state):
                if step >= PLAY_STEPS:
                    break
                move = queue.pop(0) if queue else WAIT
            values, _, _ = env._bridge.step(
                self.game.action_input_string(move), env.frame_skip, reads=self.specs, pixels=False
            )
            before, state = state, self._decode(values)
            if state["level"] != start["level"]:
                break
            if state["lives"] < start["lives"] or (step >= OPENING and paused(before, state)):
                return step, all(part == TARGET for part in parts(state)), len(moves) - len(queue)
            self.sights[self.frame + 1 + (step + 1) * env.frame_skip] = seen(state)
            snake = snake_in(state)
            if snake and state["enemy_0_timer"] >= 16:
                leaves = (step + 1) * env.frame_skip + snake.leaves
                if left is None and not snake_in(start):
                    self.hatched = snake.at, self.frame + 1 + leaves
                if left is not None and 30 < leaves - left < 60 and not state["frozen"]:
                    self.coily_hop = leaves - left
                left = leaves
                self.coily_beat = self.frame + 1 + leaves
        return step, True, len(moves) - len(queue)

    def _decode(self, values: list[int]) -> State:
        at, state = 0, {}
        for key in FIELDS:
            field = self.game.ram[key]
            state[key] = field.decode(values[at : at + field.size])
            at += field.size
        return state
