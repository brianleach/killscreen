"""Play a screen of Donkey Kong Jr. by rules: whole moves weighed against where its enemies may be.

From Junior's place every chain of whole moves of the next LOOK frames is worked out backwards,
from the frames left to the key at the end of it. Being where an enemy may come costs DEATH times
the odds that it does. The luck of the game is not looked at.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterator
from functools import cache, lru_cache
from typing import NamedTuple

import numpy as np

from killscreen.dkongjr_vines import (
    ABOUT,
    JUMP,
    KEY_VINE,
    STUCK,
    WALK,
    Hang,
    Move,
    Place,
    Stand,
    State,
    Stretch,
    Terrain,
)

LOOK, SLICE = 160, 4  # frames ahead, and frames between two looks
TIMES = LOOK // SLICE + 1
MOVES = ("noop", "left", "right", "up", "down", "jump_left", "jump_right")
TICK = 2  # frames between two times of the reckoning
TICKS = LOOK // TICK
WAIT = 4  # frames a wait lasts
# After a move to the side on a vine the next one, up and down too, waits so long, counted only
# while a direction is held. Then a move to the side takes a frame or two.
SETTLE, SIDE = 12, 2
DELAYS = 0, 6, SETTLE  # those told apart
MOST_TICKS = 60  # more than any chain takes
DEATH = 1000.0  # frames a life is worth
# What a frame of the way left counts beyond the frames looked at. The way holds dangers too: at
# one frame each, waiting for a better time never costs more than going.
AFTER = 2.0
FAR = 1500.0  # frames left counted at a place without a way to the key

# Where his body is: left of a vine, right of it, both when stretched, or neither on a floor.
NEITHER, ON_RIGHT, BOTH, ON_LEFT = 0, 1, 2, 3
NOWHERE = 255, 0, NEITHER  # a point no enemy comes near
SPARE = 4  # pixels around its reach where an enemy is too near
NEAR = 0.05  # what coming that near costs, in lives


# The ways enemies may take: their odds, how far each reaches from its middle to Junior's by where
# his body is (left, right, up, down), and x and y at each look.
Forecast = tuple[np.ndarray, np.ndarray, np.ndarray]


class Node(NamedTuple):
    """A place, and the frames a direction has to be held there before anything happens."""

    place: Place
    delay: int


class Chain(NamedTuple):
    """A few whole moves one after the other, all with the same action."""

    action: str
    to: Node
    frames: float
    cost: float  # frames, more where a stuck action could kill
    path: tuple[tuple[int, int, int], ...]  # x, y and body at each look on the way


class Moves(NamedTuple):
    """The chains between some nodes, as arrays."""

    left: np.ndarray  # frames from each node to the key
    spot: np.ndarray  # the point each node is at
    start: np.ndarray  # the node each chain starts at, in rising order
    first: np.ndarray  # the first chain of each node that has one
    to: np.ndarray
    ticks: np.ndarray
    cost: np.ndarray
    back: np.ndarray  # frames to the key from where it starts
    beyond: np.ndarray  # the node it ends at when its action is held a step too long
    waits: np.ndarray  # whether it is a wait
    late: np.ndarray  # whether it starts a step late when the action before it sticks
    path: np.ndarray  # and the points at each look on the way, then NOWHERE


def _point(terrain: Terrain, place: Place) -> tuple[int, int, int]:
    x, y = terrain.position(place)
    if isinstance(place, Stand):
        return x, y, NEITHER
    if isinstance(place, Stretch):
        return x, y, BOTH
    return x, y, ON_RIGHT if place.side > 0 else ON_LEFT


def _holds(terrain: Terrain, place: Place) -> bool:
    """Whether he can stay there. An arm out over nothing lets go."""
    return not isinstance(place, Stretch) or (
        terrain.next_vine(place.vine, place.side, place.y) is not None
    )


def _deadly(terrain: Terrain, place: Place) -> bool:
    return not _holds(terrain, place) and not terrain.drop(*terrain.position(place), place.side)


def _air(terrain: Terrain, start: Stand, move: Move) -> list[tuple[int, int, int]]:
    """The way of a jump or of a step off a floor."""
    (x, y), (_, to_y) = terrain.position(start), terrain.position(move.to)
    looks = range(SLICE, int(move.frames), SLICE)
    if move.action.startswith("jump"):
        return [
            (x + start.side * ((f - 1) // 2), y - JUMP[min(f, len(JUMP) - 1)], 0) for f in looks
        ]
    return [
        (terrain.position(move.to)[0], y + (to_y - y) * f // int(move.frames), 0) for f in looks
    ]


def _fall(terrain: Terrain, place: Place, move: Move) -> list[tuple[int, int, int]]:
    """The way of a let go of a vine."""
    (x, y), (_, to_y) = terrain.position(place), terrain.position(move.to)
    body = getattr(terrain, "fall_body", NEITHER)
    looks = range(SLICE, int(move.frames) + SLICE, SLICE)
    return [(x, min(to_y, y + (to_y - y) * f // int(move.frames)), body) for f in looks]


def chains(terrain: Terrain, node: Node) -> Iterator[Chain]:
    place, delay = node
    if _holds(terrain, place):
        yield Chain("noop", node, WAIT, WAIT, (_point(terrain, place),))
    for move in terrain.moves(place):
        if isinstance(place, Stand) and not (
            isinstance(move.to, Stand) and move.to.floor == place.floor and move.action in MOVES[:3]
        ):
            # Onto a vine, off the floor or a jump.
            air = [] if isinstance(move.to, Hang) and move.frames <= WALK else None
            path = _air(terrain, place, move) if air is None else air
            end = _point(terrain, move.to)
            to = Node(move.to, SETTLE if isinstance(move.to, Hang) else 0)
            yield Chain(move.action, to, move.frames, move.frames, (*path, end))
            continue
        if isinstance(move.to, Stand) and not isinstance(place, Stand):
            frames = move.frames + delay
            path = [_point(terrain, place)] * round(delay / SLICE) + _fall(terrain, place, move)
            yield Chain(move.action, Node(move.to, 0), frames, frames, tuple(path))
            continue
        if _deadly(terrain, move.to):
            continue
        # A few pixels at once: 3 on a floor, 4 to 6 on a vine.
        times = 3 if isinstance(place, Stand) else 2 if move.action in ("up", "down") else 1
        to, cost, moves = move.to, move.frames, [move]
        for _ in range(times - 1):
            on = next((m for m in terrain.moves(to) if m.action == move.action), None)
            if on is None or type(on.to) is not type(place):
                break
            if isinstance(on.to, Stand) and on.to.floor != place.floor:
                break
            to, cost, moves = on.to, cost + on.frames, [*moves, on]
        if isinstance(place, Stand):
            frames = len(moves) * WALK + ABOUT * (to.side != place.side)
            then = 0
        else:
            side = move.action in ("left", "right")
            frames = cost = delay + (SIDE if side else cost)
            then = SETTLE if side else 0
        between = [_point(terrain, place)] * (int(frames - 1) // SLICE)
        yield Chain(move.action, Node(to, then), frames, cost, (*between, _point(terrain, to)))


class Web:
    """Every chain on a screen."""

    def __init__(self, terrain: Terrain) -> None:
        self.terrain = terrain
        self.nodes = {
            Node(place, delay): i
            for i, (place, delay) in enumerate(
                (place, delay)
                for place in terrain.places()
                for delay in ((0,) if isinstance(place, Stand) else DELAYS)
            )
        }
        self.seen: dict[tuple[int, int, int], int] = {}
        every = [tuple(chains(terrain, node)) for node in self.nodes]
        self.all = self.arrays(list(self.nodes), every)
        self.points = np.array(list(self.seen), dtype=np.int16).T
        ends = np.cumsum([len(own) for own in every])
        self.rows = [range(end - len(own), end) for own, end in zip(every, ends, strict=True)]
        self.on = [[(self.nodes[chain.to], chain.frames) for chain in own] for own in every]

    def arrays(self, nodes: list[Node], every: list[tuple[Chain, ...]]) -> Moves:
        left = self.terrain.frames_to(self.terrain.on_vine(KEY_VINE))
        rows = [(i, chain) for i, own in enumerate(every) for chain in own]
        # Every look until the chain after it begins, as that one takes him to be safe there.
        looks = [
            max(1, (round(chain.frames / TICK) * TICK + SLICE // 2) // SLICE) for _, chain in rows
        ]
        paths = [
            [self.point(p) for p in chain.path + chain.path[-1:] * (n - len(chain.path))]
            for n, (_, chain) in zip(looks, rows, strict=True)
        ]
        longest, nowhere = max(map(len, paths)), self.point(NOWHERE)
        start = np.array([i for i, _ in rows])
        return Moves(
            np.array([min(left.get(node.place, FAR), FAR) for node in nodes]),
            np.array([self.point(_point(self.terrain, node.place)) for node in nodes]),
            start,
            np.flatnonzero(np.diff(start, prepend=-1)),
            np.array([self.nodes[chain.to] for _, chain in rows]),
            np.array([max(1, round(chain.frames / TICK)) for _, chain in rows]),
            np.array([chain.cost for _, chain in rows]),
            np.array([min(left.get(nodes[i].place, FAR), FAR) for i, _ in rows]),
            np.array([self.nodes[self.beyond(chain)] for _, chain in rows]),
            np.array([chain.action == "noop" for _, chain in rows]),
            np.array([self.late(nodes[i], chain) for i, chain in rows]),
            np.array([path + [nowhere] * (longest - len(path)) for path in paths]),
        )

    def beyond(self, chain: Chain) -> Node:
        """Where he is a step after the end of a chain whose action is held on."""
        (place, delay), action = chain.to, chain.action
        if delay:
            return chain.to
        same = (more.to for more in chains(self.terrain, chain.to) if more.action == action)
        to = next(same, chain.to)
        return to if type(to.place) is type(place) else chain.to

    @staticmethod
    def late(node: Node, chain: Chain) -> bool:
        """A jump, a fall and a step onto a vine start only when their own action is read."""
        return chain.action.startswith("jump") or type(node.place) is not type(chain.to.place)

    @staticmethod
    def local(nodes: np.ndarray, beyond: np.ndarray, to: np.ndarray) -> np.ndarray:
        """The numbers of the nodes beyond among some nodes, or of where the chain ends."""
        return np.searchsorted(nodes, np.where(np.isin(beyond, nodes), beyond, to))

    def point(self, point: tuple[int, int, int]) -> int:
        return self.seen.setdefault(point, len(self.seen))

    @lru_cache(maxsize=1024)  # noqa: B019 - one Web a screen, kept as long as the program
    def near(self, place: Place) -> tuple[np.ndarray, Moves]:
        """The nodes within LOOK frames of a place, and the chains between them. Those that lead
        out of it are no use, as the reckoning ends before."""
        far = dict.fromkeys((self.nodes[n] for n in self.nodes_at(place)), 0.0)
        heap = [(0.0, i) for i in far]
        found = []
        while heap:
            frames, at = heapq.heappop(heap)
            if frames > far[at]:
                continue
            found.append(at)
            for to, more in self.on[at]:
                then = frames + more
                if then < far.get(to, LOOK):
                    far[to] = then
                    heapq.heappush(heap, (then, to))
        nodes = np.sort(np.array(found))
        rows = np.concatenate([self.rows[i] for i in nodes])
        number = np.full(len(self.nodes), -1)
        number[nodes] = np.arange(len(nodes))
        some = self.all
        rows = rows[number[some.to[rows]] >= 0]
        start, to = number[some.start[rows]], number[some.to[rows]]
        return nodes, Moves(
            some.left[nodes],
            some.spot[nodes],
            start,
            np.flatnonzero(np.diff(start, prepend=-1)),
            to,
            some.ticks[rows],
            some.cost[rows],
            some.back[rows],
            self.local(nodes, some.beyond[rows], some.to[rows]),
            *(column[rows] for column in some[9:]),
        )

    def nodes_at(self, place: Place) -> list[Node]:
        both = [Node(place, delay) for delay in DELAYS]
        return [node for node in both if node in self.nodes] + [
            chain.to for chain in chains(self.terrain, Node(place, 0))
        ]


@cache
def web(terrain: Terrain) -> Web:
    return Web(terrain)


def _touched(points: np.ndarray, reach: np.ndarray, tracks: np.ndarray, spare: int) -> np.ndarray:
    """For each point and look the ways that touch him there, one bit each."""
    bits = np.uint64(1) << np.arange(len(reach), dtype=np.uint64)
    away = tracks[:, None, :, None, :] - np.arange(256)[:, None]  # way, body, x or y, his own, look
    boxes = reach[..., None, None] + spare  # way, body, side
    wide = (away[:, :, 0] >= -boxes[:, :, 0]) & (away[:, :, 0] <= boxes[:, :, 1])
    high = (away[:, :, 1] >= -boxes[:, :, 2]) & (away[:, :, 1] <= boxes[:, :, 3])
    by_x, by_y = np.tensordot(bits, wide, 1), np.tensordot(bits, high, 1)
    x, y, body = points
    return by_x[body, x] & by_y[body, y]


def _odds(ways: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The odds that one of the ways in each set of bits is taken."""
    odds = np.zeros(ways.shape)
    some = ways != 0
    sets, which = np.unique(ways[some], return_inverse=True)
    bits = (sets[:, None] >> np.arange(len(weights), dtype=np.uint64)) & np.uint64(1)
    odds[some] = np.minimum(bits.astype(float) @ weights, 1.0)[which]
    return odds


LOOKS = np.arange(TIMES)


class Danger:
    """What the chains meet on their way."""

    def __init__(self, points: np.ndarray, ahead: Forecast) -> None:
        self.weights, reach, tracks = ahead
        self.touched = [_touched(points, reach, tracks, spare) for spare in (0, SPARE)]
        self.hot = self.touched[1].any(1)

    def of(self, moves: Moves, looks: np.ndarray, now: bool) -> np.ndarray:
        """The risk of each chain when it starts at each look. What touches him where he is was
        counted when he came there, but `now` he has lived with it."""
        risk = np.zeros((len(moves.to), len(looks)))
        some = np.flatnonzero(self.hot[moves.path].any(1))
        path, here = moves.path[some], moves.spot[moves.start[some]]
        for touched, price in zip(self.touched, (1.0, NEAR), strict=True):
            met = np.zeros((len(some), len(looks)), np.uint64)
            for step in range(path.shape[1]):
                met |= touched[path[:, step]][:, np.minimum(looks + step + 1, TIMES - 1)]
            if not now:
                met &= ~touched[here][:, looks]
            risk[some] += price * _odds(met, self.weights)
        return np.minimum(risk, 1.0)

    def slip(self, moves: Moves, spot: np.ndarray) -> np.ndarray:
        """The risk of a step more of each chain when it ends at each look."""
        risk = np.zeros((len(moves.to), TIMES))
        held = ~moves.waits & ~moves.late
        some = np.flatnonzero(held & (moves.beyond != moves.to) & self.hot[spot[moves.beyond]])
        to, beyond = spot[moves.to[some]], spot[moves.beyond[some]]
        later = np.minimum(LOOKS + 1, TIMES - 1)
        for touched, price in zip(self.touched, (1.0, NEAR), strict=True):
            risk[some] += price * _odds(touched[beyond][:, later] & ~touched[to], self.weights)
        return np.minimum(risk, 1.0)


class Worth:
    """What each node is worth at each tick, and what it is worth if he has to wait there first."""

    def __init__(self, moves: Moves, danger: Danger) -> None:
        self.moves = moves
        self.risk, self.slip = (
            danger.of(moves, LOOKS, False).T.copy(),
            danger.slip(moves, moves.spot),
        )
        self.size = len(moves.left)
        self.best = np.tile(AFTER * moves.left, (TICKS + MOST_TICKS + 1, 1))
        self.idle = self.best + WAIT
        self.held, self.late = (
            np.flatnonzero(~moves.waits & ~moves.late),
            np.flatnonzero(moves.late),
        )
        self.begin, self.home = moves.start[moves.first], np.flatnonzero(moves.left <= 0)
        self.waits = np.flatnonzero(moves.waits)

    def of(
        self, moves: Moves, held: np.ndarray, risk: np.ndarray, slip: np.ndarray, tick: int
    ) -> np.ndarray:
        """What each chain is worth if it starts at the tick; an action that sticks carries the
        `held` ones on."""
        lost = DEATH + AFTER * moves.back
        ends = (tick + moves.ticks) * self.size
        on = self.best.ravel().take(ends + moves.to)
        looks = np.minimum((tick + moves.ticks[held]) * TICK // SLICE, TIMES - 1)
        hit = slip[held, looks]
        further = hit * lost[held]
        further += (1 - hit) * self.idle.ravel().take(ends[held] + moves.beyond[held])
        on[held] += STUCK * (further - on[held])
        return moves.cost + risk * lost + (1 - risk) * on

    def fill(self, tick: int) -> None:
        moves, late = self.moves, self.late
        value = self.of(moves, self.held, self.risk[tick * TICK // SLICE], self.slip, tick)
        self.idle[tick, self.begin] = np.minimum.reduceat(value, moves.first)
        self.idle[tick, moves.start[self.waits]] = value[self.waits]
        value[late] += STUCK * (self.idle[tick, moves.start[late]] - value[late])
        self.best[tick, self.begin] = np.minimum.reduceat(value, moves.first)
        self.best[tick, self.home] = self.idle[tick, self.home] = 0.0


def _place(terrain: Terrain, state: State) -> Place | None:
    """Junior's place. After a let go at the height of a floor he stands on it, and can walk, while
    the game still has him falling."""
    return terrain.place({**state, "junior_falling": 0})


# What is looked at besides the enemies.
FIELDS = tuple(
    f"junior_{name}" for name in ("x", "y", "wait", "on_vine", "faces_right", "jumping", "falling")
)
FIELDS += tuple(
    name for i in range(21) for name in (f"vine_pos_{i}_x", f"vine_y0_{i}_y", f"vine_y1_{i}_y")
)


class Rules:
    """The rules for one screen: its terrain, its enemies' ways, and the fields those go by."""

    def __init__(
        self,
        terrain: Callable[[State], Terrain],
        forecast: Callable[[State], Forecast],
        fields: tuple[str, ...],
    ) -> None:
        self.terrain, self.forecast, self.fields = terrain, forecast, FIELDS + fields
        # The view and whoever plays ask for the same state.
        self._kept = lru_cache(maxsize=1)(self._worths)

    def worths(self, state: State) -> dict[str, float]:
        """Frames to the key, with a life lost counted as DEATH, by the best way that begins with
        each action. Empty where nothing can be chosen."""
        return self._kept(tuple(state.get(field, 0) for field in self.fields))

    def open_worths(self, state: State, last: str) -> dict[str, float]:
        """The worths of what he can do, given the action the game was last given."""
        if last.startswith("jump"):
            # The game sees only the button go down.
            return {m: w for m, w in self.worths(state).items() if not m.startswith("jump")}
        return self.worths(state)

    def way(self, state: State, last: str) -> str:
        worth = self.open_worths(state, last)
        return min(worth, key=worth.get, default="noop")

    def _worths(self, values: tuple[int, ...]) -> dict[str, float]:
        state = dict(zip(self.fields, values, strict=True))
        terrain = self.terrain(state)
        place = _place(terrain, state)
        if place is None:
            return {}
        net = web(terrain)
        nodes, moves = net.near(place)
        own = tuple(
            chains(terrain, Node(place, 0 if isinstance(place, Stand) else state["junior_wait"]))
        )
        # Rounded up: with less to wait later than now, he would stand still for ever.
        settled = Node(place, next((d for d in DELAYS if d >= state["junior_wait"]), SETTLE))
        own = tuple(
            c._replace(to=settled if c.action == "noop" and settled in net.nodes else c.to)
            for c in own
        )
        danger = Danger(net.points, self.forecast(state))
        worth = Worth(moves, danger)
        for tick in range(TICKS - 1, -1, -1):
            worth.fill(tick)
        first = net.arrays([Node(place, 0)], [own])
        first = first._replace(
            to=np.searchsorted(nodes, first.to), beyond=net.local(nodes, first.beyond, first.to)
        )
        risk, slip = danger.of(first, LOOKS[:1], True)[:, 0], danger.slip(first, moves.spot)
        held = np.flatnonzero(~first.waits & ~first.late)
        value = worth.of(first, held, risk, slip, 0)
        return dict(zip([chain.action for chain in own], value.tolist(), strict=True))
