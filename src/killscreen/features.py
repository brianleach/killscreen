"""Observations read from RAM as float vectors: "maze" for Pac-Man, "dkong" and "qbert".

The maze view says what Pac-Man can reach, and how soon each ghost can. Distances are in
tiles along the corridors. A ghost's are for the way it is heading, since it cannot turn
back by choice; the few tiles where ghosts may not turn up are ignored.

The Donkey Kong view says where Mario is on the way up the barrel screen, and which
barrels and fireballs are near him or near the ladder he goes to next. "dkong_wide" is the
same values with more after them, mostly when each barrel will be over his next ladder, and
"dkong_levels" adds what differs from level to level: where wild barrels will land, and
which ladders barrels may come down to him.

The Q*bert view says what each of the four hops would do, how far the enemies are from
where it lands, and what is left to do on the whole pyramid.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from killscreen.dkong_route import (
    DROPS,
    LADDERS,
    barrel_way,
    best_ladder,
    distance_left,
    girder_at,
    ground,
    wild_way,
)
from killscreen.game import GameDef
from killscreen.maze import Maze
from killscreen.qbert_forecast import chances
from killscreen.qbert_route import (
    COILY,
    CUBES,
    DISCS,
    DISTANCE,
    FROM_LEFT,
    FROM_RIGHT,
    GREEN_BALL,
    HOPS,
    MOVES,
    NUMBER,
    RED_BALL,
    SLICK_OR_SAM,
    SLOTS,
    TARGET,
    coily_hop,
    cube_at,
    disc_field,
    landings_needed,
    on_pyramid,
    parts,
    rule,
    spot,
)
from killscreen.text import tile_position

WAYS = ("up", "down", "left", "right")
FAR = 60
# Nobody moves this many pixels in a step, except through the tunnel or to a start position.
JUMP = 16


def feature_count(game: GameDef) -> int:
    ghosts = len(game.ghosts)
    return len(WAYS) * (8 + 2 * ghosts) + 8 * ghosts + 12


def heading(dx: int, dy: int, before: int) -> int:
    """1-4 for up, down, left, right; `before` when standing still or moved elsewhere."""
    if (dx, dy) == (0, 0) or max(abs(dx), abs(dy)) > JUMP:
        return before
    if abs(dx) > abs(dy):
        # pacman_x and the ghosts' x grow to the left.
        return 3 if dx > 0 else 4
    return 2 if dy > 0 else 1


class MazeView:
    """Call `forget` when a game starts, then `observe` once per step."""

    def __init__(self, game: GameDef, vram: bytes) -> None:
        self.game = game
        self._build(vram)
        self.forget()

    def _build(self, vram: bytes) -> None:
        spec = self.game.text
        assert spec is not None
        maze = Maze(self.game, vram)
        self.tiles = sorted(maze.next)
        self.number = {at: i for i, at in enumerate(self.tiles)}
        self.where = np.array(self.tiles)
        self.next = np.full((len(self.tiles), 5), -1)
        for at, ahead in maze.next.items():
            for way, to in ahead.items():
                self.next[self.number[at], 1 + WAYS.index(way)] = self.number[to]
        self.ways_on = [[to for to in ahead if to >= 0] for ahead in self.next[:, 1:].tolist()]
        self.junction = (self.next >= 0).sum(axis=1) >= 3
        self.cells = np.array(
            [c * spec.grid_stride + r + spec.grid_row_offset for c, r in self.tiles]
        )
        # Everything in the grid that is not floor: walls, the house, and any text over them.
        self.solid = np.zeros(spec.vram_bytes, dtype=bool)
        rows = np.arange(spec.vram_bytes) % spec.grid_stride - spec.grid_row_offset
        self.solid[(rows >= 0) & (rows < spec.grid_height)] = True
        self.solid[self.cells] = False
        self.reached: dict[tuple[int, int, bool], np.ndarray] = {}

    def _new_maze(self, vram: bytes) -> bool:
        """Whether there is floor where there was none, on a board that has its dots.

        A level can have another maze, first seen with "READY!" over some of its floor.
        A board without dots is still being drawn, or is not a maze.
        """
        spec = self.game.text
        assert spec is not None
        tiles = np.frombuffer(vram, dtype=np.uint8)
        dots = (tiles == spec.dot_tile) | (tiles == spec.energizer_tile)
        return bool(dots.any() and ((dots | (tiles == spec.empty_tile)) & self.solid).any())

    def _reach(self, start: int, way: int, *, turns_back: bool) -> np.ndarray:
        """Tiles from `start` to every tile, facing `way` (0: free to go any way)."""
        known = self.reached.get((start, way, turns_back))
        if known is not None:
            return known
        back = {1: 2, 2: 1, 3: 4, 4: 3}
        found = np.full(len(self.tiles), FAR, dtype=np.int16)
        found[start] = 0
        queue, seen = deque([(start, way, 0)]), set()
        while queue:
            at, facing, count = queue.popleft()
            for turn in range(1, 5):
                to = self.next[at, turn]
                key = to if turns_back else (to, turn)
                if to < 0 or key in seen or (not turns_back and turn == back.get(facing)):
                    continue
                seen.add(key)
                found[to] = min(found[to], count + 1)
                queue.append((to, turn, count + 1))
        self.reached[start, way, turns_back] = found
        return found

    def forget(self) -> None:
        self.before: dict[str, int] | None = None
        self.facing = {name: 0 for name in ("pacman", *(g.name for g in self.game.ghosts))}

    def _tile(self, at: tuple[int, int]) -> int:
        """The tile at `at`, or the nearest one for the ghost house and the tunnel's ends."""
        if at in self.number:
            return self.number[at]
        return int(np.abs(self.where - at).sum(axis=1).argmin())

    def _follow(self, state: dict[str, int]) -> None:
        """Take everyone's heading from how they moved since the step before."""
        if self.before is not None:
            for name, way in self.facing.items():
                dx, dy = (state[f"{name}_{axis}"] - self.before[f"{name}_{axis}"] for axis in "xy")
                self.facing[name] = heading(dx, dy, way)

    def _ghost_reach(self, name: str, at: tuple[int, int]) -> np.ndarray:
        """Tiles from the ghost at `at` to every tile, as it cannot turn back."""
        return self._reach(self._tile(at), self.facing[name], turns_back=False)

    def observe(self, state: dict[str, int], vram: bytes) -> np.ndarray:
        spec = self.game.text
        assert spec is not None
        if self.before is not None and any(state[k] != self.before[k] for k in ("level", "lives")):
            # Everyone goes back to a start position, facing a way not seen yet.
            self.forget()
        self._follow(state)
        self.before = state
        if self._new_maze(vram):
            self._build(vram)
        tiles = np.frombuffer(vram, dtype=np.uint8)[self.cells]
        energizers = np.flatnonzero(tiles == spec.energizer_tile)
        dots = np.flatnonzero((tiles == spec.dot_tile) | (tiles == spec.energizer_tile))
        pacman = tile_position(self.game, state["pacman_x"], state["pacman_y"])
        here = self._tile(pacman)

        hunters = np.full(len(self.tiles), FAR, dtype=np.int16)
        ghosts = []
        for ghost in self.game.ghosts:
            name = ghost.name
            at = tile_position(self.game, state[f"{name}_x"], state[f"{name}_y"])
            # In the house, or parked above the maze while Pac-Man dies; the tunnel is neither.
            away = at not in self.number and (0 <= at[0] < spec.grid_width or at[1] < 0)
            out = state[f"{name}_state"] == 0 and not away
            scared = bool(state[f"{name}_frightened"])
            reach = self._ghost_reach(name, at)
            if out and not scared:
                hunters = np.minimum(hunters, reach)
            ghosts.append((name, at, out, scared, reach))

        values: list[float] = []
        for way in range(1, 5):
            to = self.next[here, way]
            if to < 0:
                values += [0.0] * (8 + 2 * len(ghosts))
                continue
            mine = self._reach(to, 0, turns_back=True) + 1
            safe = mine + 1 < hunters
            room = self._room(here, to, safe)
            count = len(room) - 2 + int(safe[to])
            inside = np.zeros(len(self.tiles), dtype=bool)
            inside[room] = True
            values += [
                1.0,
                float(safe[to]),
                min(count, 60) / 60,
                min(int(self.junction[room[1:]].sum()) if safe[to] else 0, 12) / 12,
                min(int(mine[dots].min()) if len(dots) else 40, 40) / 40,
                min(int(mine[energizers].min()) if len(energizers) else 40, 40) / 40,
                min(int(hunters[to]), 30) / 30,
                int(inside[dots].sum()) / 30,
            ]
            for _, _, out, scared, reach in ghosts:
                far = min(int(reach[to]), 30) / 30
                values += [far, (1 - far) if scared and out else 0.0]
        for name, at, out, scared, _ in ghosts:
            values += [
                float(out),
                float(scared),
                (at[0] - pacman[0]) / 28,
                (at[1] - pacman[1]) / 31,
            ]
            values += [float(self.facing[name] == way) for way in range(1, 5)]
        values += [
            min(state["energizer_timer"], 720) / 720,
            len(dots) / 244,
            min(state["level"], 20) / 20,
            pacman[0] / 28,
            pacman[1] / 31,
            (state["pacman_x"] & 7) / 8,
            (state["pacman_y"] & 7) / 8,
        ]
        values += [float(self.facing["pacman"] == way) for way in range(5)]
        return np.array(values, dtype=np.float32)

    def _room(self, here: int, to: int, safe: np.ndarray) -> list[int]:
        """`here`, `to`, and every tile past `to` that Pac-Man reaches before a ghost."""
        reached = safe.tolist()
        room, seen = [here, to], {here, to}
        queue = deque([to] if reached[to] else [])
        while queue:
            for ahead in self.ways_on[queue.popleft()]:
                if ahead not in seen and reached[ahead]:
                    seen.add(ahead)
                    room.append(ahead)
                    queue.append(ahead)
        return room


def _slot_fields(name: str, count: int) -> list[tuple[str, str, str]]:
    return [(f"{name}_{i}_status", f"{name}_{i}_x", f"{name}_{i}_y") for i in range(count)]


BARRELS, FIREBALLS = _slot_fields("barrel", 10), _slot_fields("fireball", 5)


class Thing(NamedTuple):
    """A barrel or fireball, with how far it moved since the last step."""

    x: int
    y: int
    dx: int
    dy: int
    slot: int


def _things(
    state: dict[str, int], before: dict[str, int] | None, slots: list[tuple[str, str, str]]
) -> list[Thing]:
    found = []
    for slot, (status, x, y) in enumerate(slots):
        if not state[status]:
            continue
        dx = dy = 0
        if before and before[status]:
            dx, dy = state[x] - before[x], state[y] - before[y]
            if max(abs(dx), abs(dy)) > JUMP:  # the slot was given to a new one
                dx = dy = 0
        found.append(Thing(state[x], state[y], dx, dy, slot))
    return found


def _part(value: float, most: float) -> float:
    """`value` as a share of `most`, kept within -1 and 1."""
    return max(-1.0, min(1.0, value / most))


def _slots(
    things: list[Thing], count: int, width: int, describe: Callable[[Thing], list[float]]
) -> list[float]:
    """The first `count` things, each as 1 and its `width` values; zeros where there are fewer."""
    values: list[float] = []
    for thing in things[:count]:
        values += [1.0, *describe(thing)]
    return values + [0.0] * ((1 + width) * count - len(values))


def dkong_feature_count() -> int:
    mario, route, ladder = 15, 8, 5
    level, above, falling, near = 2 * 2 * 7, 2 * 5, 2 * 2 * 5, (3 + 2) * 5
    return mario + route + ladder + level + above + falling + near


class DkongView:
    """Call `forget` when a game starts, then `observe` once per step."""

    def __init__(self) -> None:
        self.forget()

    def forget(self) -> None:
        self.before: dict[str, int] | None = None

    def observe(self, state: dict[str, int]) -> np.ndarray:
        before, self.before = self.before, state
        if before and (
            before["lives"] != state["lives"]
            or before["screen"] != state["screen"]
            or not before["mario_alive"]
        ):
            # Mario and the barrels go back to their start positions.
            before = None
        x, y = state["mario_x"], state["mario_y"]
        climbing, jumping = bool(state["mario_on_ladder"]), bool(state["mario_jumping"])
        girder = girder_at(x, y)
        if climbing and girder and y > ground(girder, x):
            # girder_at puts the last steps of a ladder on the girder above.
            girder -= 1
        ladder = best_ladder(girder, x)
        mario_dx, mario_dy = (x - before["mario_x"], y - before["mario_y"]) if before else (0, 0)
        floor = ground(girder, x)

        values = [float(girder == i) for i in range(6)]
        values += [
            x / 255,
            _part(floor - y, 32),
            float(climbing),
            float(jumping),
            _part(state["mario_jump_frames"] if jumping else 0, 42),
            float(bool(state["mario_past_apex"]) and jumping),
            _part(mario_dx, 8),
            _part(mario_dy, 8),
            float(bool(state["mario_hammer"])),
        ]
        to_ladder = ladder - x
        values += [
            _part(to_ladder, 150),
            _part(to_ladder, 16),
            _part(to_ladder, 4),
            float(abs(to_ladder) <= 2),
            distance_left(state) / 620,
            state["bonus_left"] / 50,
            float(bool(state["oil_lit"])),
            state["difficulty"] / 5,
        ]
        nearest = min(LADDERS[girder], key=lambda full: abs(full - x))
        on_full = abs(nearest - x) <= 4
        values += [
            _part(nearest - x, 32),
            float(climbing and on_full),
            float(climbing and not on_full),
            _part(floor - y, 32) if climbing else 0.0,
            _part(y - ground(girder + 1, nearest), 40) if climbing else 0.0,
        ]

        def rolling(thing: Thing) -> list[float]:
            away, speed = thing.x - x, thing.dx - mario_dx
            closing = away * speed < 0
            return [
                _part(away, 120),
                _part(away, 32),
                _part(thing.dx, 6),
                float(closing),
                _part(abs(away) / max(0.5, abs(speed)) if closing else 30, 30),
                _part(thing.y - y, 12),
            ]

        def around(thing: Thing) -> list[float]:
            return [
                _part(thing.x - x, 60),
                _part(thing.y - y, 60),
                _part(thing.dx, 6),
                _part(thing.dy, 6),
            ]

        def overhead(thing: Thing) -> list[float]:
            return [
                _part(y - thing.y, 100),
                _part(thing.dy, 6),
                _part(thing.x - ladder, 8),
                _part(thing.dx, 6),
            ]

        def distance(thing: Thing) -> int:
            return (thing.x - x) ** 2 + (thing.y - y) ** 2

        barrels = _things(state, before, BARRELS)
        level = [
            b
            for b in barrels
            if abs(b.y - y) <= 14 or (girder_at(b.x, b.y) == girder and abs(b.dy) <= 2)
        ]
        level.sort(key=lambda b: abs(b.x - x))
        shown = []
        for side in ([b for b in level if b.x >= x], [b for b in level if b.x <= x]):
            values += _slots(side, 2, 6, rolling)
            shown.append((side, 2))
        above = [b for b in barrels if b.y < y - 14 and girder_at(b.x, b.y) == girder + 1]
        above.sort(key=lambda b: abs(b.x - ladder))
        values += _slots(above, 2, 4, around)
        shown.append((above, 2))
        lowest_first = sorted((b for b in barrels if 8 < y - b.y < 110), key=lambda b: -b.y)
        for column in (ladder, x):
            over = [b for b in lowest_first if abs(b.x - column) <= 10]
            values += _slots(over, 2, 4, overhead)
            shown.append((over, 2))
        nearest_first = sorted(barrels, key=distance)
        values += _slots(nearest_first, 3, 4, around)
        shown.append((nearest_first, 3))
        self.girder, self.shown = girder, shown
        values += _slots(sorted(_things(state, before, FIREBALLS), key=distance), 2, 4, around)
        return np.array(values, dtype=np.float32)


# The barrel lists of DkongView: right, left, above, over the ladder, over Mario, nearest.
SHOWN = 2 + 2 + 2 + 2 + 2 + 3
ARRIVALS = 3
# Pixels in a step of 4 frames: a barrel rolling, Mario walking and Mario climbing.
ROLL, WALK, CLIMB = 4.0, 3.0, 1.75


def dkong_wide_feature_count(actions: int) -> int:
    mario, kong = 3 + actions, 4
    return dkong_feature_count() + mario + kong + 3 * SHOWN + 2 * (2 + 5 * ARRIVALS) + 3 * ARRIVALS


class DkongWideView(DkongView):
    """DkongView's values, then what it leaves out: Mario's last move, what each barrel shown
    is doing, and when barrels will pass over his next ladder and reach him.

    Kong's throw is ahead of the screen: RAM says a barrel is wild 48 frames before he lets
    it go, and until then a wild throw looks like any other."""

    def __init__(self, actions: int) -> None:
        super().__init__()
        self.actions = actions

    def observe(self, state: dict[str, int], last_action: int) -> np.ndarray:
        old = super().observe(state)
        x, y, girder = state["mario_x"], state["mario_y"], self.girder
        drift = state["mario_jump_dx"]
        values = [
            state["mario_landing"] / 4,
            float(bool(state["mario_fell"])),
            float((drift & 0x8000 == 0) - (drift & 0x8000 != 0)) if drift else 0.0,
        ]
        values += [float(last_action == i) for i in range(self.actions)]
        values += [
            float(bool(state["throw_wanted"])),
            float(bool(state["throwing"])),
            float(state["next_barrel"] & 1),
            float(state["next_barrel"] >> 7),
        ]
        for things, count in self.shown:
            for i in range(count):
                if i < len(things):
                    slot = things[i].slot
                    motion = state[f"barrel_{slot}_motion"]
                    wild = float(state[f"barrel_{slot}_wild"] == 1)
                    values += [float(motion & 1), wild, float(motion >> 3 & 1)]
                else:
                    values += [0.0] * 3

        rolling = [
            tuple(state[f"barrel_{slot}_{part}"] for part in ("x", "y", "motion", "foot", "speed"))
            for slot in range(len(BARRELS))
            if state[f"barrel_{slot}_status"] == 1 and state[f"barrel_{slot}_wild"] != 1
        ]

        def arrivals(on: int, column: int) -> list[float]:
            """Steps until rolling barrels reach a column of a girder, soonest first."""
            ways = (barrel_way(*barrel, on, column) for barrel in rolling)
            return sorted(way / ROLL for way in ways if way is not None)[:ARRIVALS]

        best = best_ladder(girder, x)
        others = [ladder for ladder in LADDERS[girder] if ladder != best]
        for ladder in (best, *others[:1]):
            to_foot = abs(ladder - x) / WALK
            top = to_foot + max(0.0, y - ground(girder + 1, ladder)) / CLIMB
            values += [1.0, _part(ladder - x, 150)]
            soonest = arrivals(girder + 1, ladder)
            for steps in soonest:
                values += [
                    1.0,
                    _part(steps, 60),
                    _part(steps, 16),
                    _part(steps - top, 16),
                    _part(steps - to_foot, 16),
                ]
            values += [0.0] * (5 * (ARRIVALS - len(soonest)))
        if not others:
            values += [0.0] * (2 + 5 * ARRIVALS)
        soonest = arrivals(girder, x)
        for steps in soonest:
            values += [1.0, _part(steps, 60), _part(steps, 16)]
        values += [0.0] * (3 * (ARRIVALS - len(soonest)))
        return np.concatenate([old, np.array(values, dtype=np.float32)])


WILD, DROP_LADDERS = 2, 3


def dkong_levels_feature_count(actions: int) -> int:
    return dkong_wide_feature_count(actions) + 6 + WILD * (1 + 7) + DROP_LADDERS * (1 + 7)


class DkongLevelsView(DkongWideView):
    """DkongWideView's values, then how hard the level is, where wild barrels will land on
    Mario's girder, and when barrels may come down each ladder to it."""

    def observe(self, state: dict[str, int], last_action: int) -> np.ndarray:
        old = super().observe(state, last_action)
        x, girder = state["mario_x"], self.girder
        ladder = best_ladder(girder, x)
        thrown = state["bonus_start"] - state["bonus_left"]
        values = [
            min(state["level"], 5) / 5,
            state["bonus_left"] / max(1, state["bonus_start"]),
            # The chance that a barrel with Mario below may take a ladder. It then does if he
            # moves towards it, and one time in four if not.
            (state["difficulty"] // 2 + 1) / 4,
            # The first barrel is always wild and the next two never are.
            *(float(thrown == i) for i in range(3)),
        ]

        landings, rolling, descending = [], [], []
        for slot in range(len(BARRELS)):
            b = {
                part: state[f"barrel_{slot}_{part}"]
                for part in ("status", "wild", "x", "y", "motion", "foot", "speed")
            }
            if b["status"] != 1:
                continue
            if b["wild"] == 1:
                speed = (b["speed"] ^ 0x80) - 0x80 + state[f"barrel_{slot}_speed_part"] / 256
                way = wild_way(b["x"], b["y"], speed, state[f"barrel_{slot}_air"], girder, state)
                if way is not None:
                    landings.append((*way, speed))
                continue
            rolling.append((b["x"], b["y"], b["motion"], b["foot"], b["speed"]))
            if b["motion"] & 1 and girder_at(b["x"], b["foot"]) == girder:
                descending.append((b["x"], max(0, b["foot"] - b["y"]) / ROLL))
        landings.sort()
        for frames, at, hits, speed in landings[:WILD]:
            steps = frames / 4
            values += [
                1.0,
                hits / 5,
                _part(steps, 60),
                _part(steps, 16),
                _part(at - x, 120),
                _part(at - x, 16),
                _part(at - ladder, 16),
                _part(speed, 2),
            ]
        values += [0.0] * (8 * (WILD - len(landings[:WILD])))

        drops = sorted(DROPS[girder], key=lambda drop: abs(drop - x))
        for drop in drops:
            ways = (barrel_way(*barrel, girder + 1, drop) for barrel in rolling)
            top = min((way / ROLL for way in ways if way is not None), default=60.0)
            foot = min((steps for at, steps in descending if abs(at - drop) <= 4), default=None)
            values += [
                1.0,
                _part(drop - x, 150),
                _part(drop - x, 16),
                _part(top, 60),
                _part(top, 16),
                float(foot is not None),
                _part(foot, 16) if foot is not None else 0.0,
                (ground(girder, drop) - ground(girder + 1, drop)) / ROLL / 16,
            ]
        values += [0.0] * (8 * (DROP_LADDERS - len(drops)))
        return np.concatenate([old, np.array(values, dtype=np.float32)])


# The views of the barrel screen, each the one before with more values after it.
BARREL_VIEWS = {"dkong": DkongView, "dkong_wide": DkongWideView, "dkong_levels": DkongLevelsView}


def barrel_feature_count(mode: str, actions: int) -> int:
    return {
        "dkong": dkong_feature_count(),
        "dkong_wide": dkong_wide_feature_count(actions),
        "dkong_levels": dkong_levels_feature_count(actions),
    }[mode]


def widens_to(meta: dict, mode: str) -> bool:
    """Whether the values a checkpoint was trained on are the first of the wider view `mode`."""
    views = list(BARREL_VIEWS)
    return (
        mode in views
        and meta["obs_mode"] in views[: views.index(mode)]
        and meta["obs_shape"] == [barrel_feature_count(meta["obs_mode"], meta["n_actions"])]
    )


QBERT_ENEMIES = 5
_KINDS = (GREEN_BALL, RED_BALL, (FROM_LEFT,), (FROM_RIGHT,), SLICK_OR_SAM, COILY)
# How far the side walkers get with each kind of hop, in pixels: up along the side of the
# pyramid, or level across it.
_WALKS = {FROM_LEFT: ((17, 24), (33, 0)), FROM_RIGHT: ((-16, 24), (-33, 0))}


def qbert_feature_count() -> int:
    hops, here, board = 4 * 11, 3, 28 + 28 + 2 + 5 + 1
    qbert, coily, enemy = 4, 11, 1 + len(_KINDS) + 6
    clocks, living = 5, 2 * (1 + len(MOVES))
    seen = hops + here + board + qbert + coily + QBERT_ENEMIES * enemy + len(DISCS)
    return seen + clocks + living


# Where a hop's values say that there is a cube or a disc to land on, by move.
QBERT_HOPS = np.arange(len(MOVES))[:, None] * 11 + [0, 1]
# The chance to live on after noop and after each hop, at the end of the view.
QBERT_LIVES_ON = np.arange(qbert_feature_count() - 2 * len(MOVES) - 1, qbert_feature_count(), 2)


class QbertView:
    """Call `observe` once per step. It needs nothing but the state it is given.

    An enemy's coming turn is not in it, but Coily's next hop is, as it follows from where
    Q*bert stands. The clocks are in it, which the screen does not show: when each enemy hops,
    when the next one comes and how long a freeze lasts, and how many green balls are to come.
    """

    def observe(self, state: dict[str, int]) -> np.ndarray:
        after = rule(state)
        need = landings_needed(after)
        cubes = parts(state)
        todo = [need[part] for part in cubes]
        cube = cube_at(state)
        # Off an edge, which is a disc ride or his death, the nearest cube stands in.
        here = NUMBER[cube] if on_pyramid(cube) else NUMBER[_onto_pyramid(cube)]

        coily = coily_next = None
        if state["coily"] == 2 and state["enemy_0_active"] and state["enemy_0_kind"] in COILY:
            coily = NUMBER.get((state["enemy_0_row"], state["enemy_0_col"]))
        if coily is not None:
            coily_next = NUMBER.get(coily_hop(CUBES[coily], CUBES[here]), coily)

        # Where each harmful enemy but Coily is or will land, and where it may go from there.
        heading: list[tuple[float, float]] = []
        coming: list[tuple[float, float]] = []
        others = []
        for slot, (active, kind_key, x_key, y_key, timer, row, column) in enumerate(SLOTS):
            if not state[active] or (slot == 0 and coily is not None):
                continue
            kind, x, y = state[kind_key], state[x_key], state[y_key]
            at = (state[row], state[column])
            others.append((kind, x - state["qbert_x"], y - state["qbert_y"], state[timer]))
            if kind in _WALKS:
                heading.append((x, y))
                coming += [(x + dx, y + dy) for dx, dy in _WALKS[kind]]
            elif kind in (*RED_BALL, *COILY):
                heading.append(spot(at))
                coming += [spot((at[0] + 1, at[1])), spot((at[0] + 1, at[1] + 1))]

        def closest(cube_number: int, spots: list[tuple[float, float]]) -> float:
            x, y = spot(CUBES[cube_number])
            return min((max(abs(x - a), abs(y - b)) for a, b in spots), default=64) / 64

        values: list[float] = []
        for move in MOVES:
            to = HOPS[here].get(move)
            field = disc_field(CUBES[here], move)
            disc = float(field is not None and state[field] != 0)
            if to is None:
                values += [0.0, disc] + [0.0] * 9
                continue
            changed = after[cubes[to]]
            left = [i for i, count in enumerate(todo) if count and i != to]
            if need[changed]:
                left.append(to)
            values += [
                1.0,
                disc,
                float(todo[to] > 0 and changed == TARGET),
                float(need[changed] < todo[to]),
                float(need[changed] > todo[to]),
                min((DISTANCE[to][i] for i in left), default=12) / 12,
                min(1.0, closest(to, heading)),
                min(1.0, closest(to, coming)),
                (DISTANCE[to][coily] if coily is not None else 12) / 12,
                (DISTANCE[to][coily_next] if coily_next is not None else 12) / 12,
                len(HOPS[to]) / 4,
            ]
        values += [
            min(1.0, closest(here, heading)),
            min(1.0, closest(here, coming)),
            (DISTANCE[here][coily_next] if coily_next is not None else 12) / 12,
        ]
        values += [count / 2 for count in todo]
        values += [float(i == here) for i in range(len(CUBES))]
        level = min(state["level"] // 4, 4)
        values += [sum(todo) / 56, sum(count > 0 for count in todo) / 28]
        values += [float(level == i) for i in range(5)]
        values += [min(state["level"], 35) / 35]
        values += [
            float(on_pyramid(cube)),
            float(state["qbert_timer"] >= 16),
            _part(max(0, state["qbert_timer"] - 16), 8),
            float(bool(state["on_disc"])),
        ]
        # The purple ball counts among the others; this says that there is one.
        values += [float(state["coily"] == 1), float(coily is not None)]
        if coily is None or coily_next is None:
            values += [0.0] * 9
        else:
            (row, column), (next_row, next_column) = CUBES[coily], CUBES[coily_next]
            standing = state["enemy_0_timer"] >= 16
            values += [
                DISTANCE[here][coily] / 12,
                (row - CUBES[here][0]) / 6,
                (column - CUBES[here][1]) / 6,
                (next_row - CUBES[here][0]) / 6,
                (next_column - CUBES[here][1]) / 6,
                float(standing),
                _part(state["enemy_0_timer"] - 16, 16) if standing else 0.0,
                _part(state["enemy_0_x"] - state["qbert_x"], 64),
                _part(state["enemy_0_y"] - state["qbert_y"], 64),
            ]

        def enemy(thing: tuple[int, int, int, int]) -> list[float]:
            kind, dx, dy, timer = thing
            return [
                *(float(kind in kinds) for kinds in _KINDS),
                _part(dx, 128),
                _part(dy, 128),
                _part(dx, 32),
                _part(dy, 32),
                float(timer >= 16),
                _part(timer - 16, 16) if timer >= 16 else 0.0,
            ]

        others.sort(key=lambda thing: max(abs(thing[1]), abs(thing[2])))
        for i in range(QBERT_ENEMIES):
            values += [1.0, *enemy(others[i])] if i < len(others) else [0.0] * (7 + len(_KINDS))
        values += [float(state[key] != 0) for key in DISCS]
        frozen = bool(state["frozen"])
        values += [
            float(frozen),
            _part(state["freeze_timer"], 400) if frozen else 0.0,
            _part(state["spawn_timer"], 160),
            state["greens_left"] / 4,
            min(state["lives"], 5) / 5,
        ]
        for lives_through, lives_on in chances(state):
            values += [lives_through, lives_on]
        return np.array(values, dtype=np.float32)


def _onto_pyramid(cube: tuple[int, int]) -> tuple[int, int]:
    row = min(max(cube[0], 1), 7)
    return row, min(max(cube[1], 1), row)
