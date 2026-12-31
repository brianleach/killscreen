"""What a policy sees on Donkey Kong Jr.'s springboard screen: a float vector worked out from one
state and the move the game was last given.

On the vines and the top floor most of it is what each move is worth by the rules of
dkongjr_spring_rules, and before them whether a jump begun now or a little later is carried on by
the platform or a rope. Not on the screen, but in it or in those: the frames until his next move
on a vine can start (`junior_wait`); how far the platforms and ropes are into their next pixel
(`tick`, `count`) and which part of its way up and down the first rope is in (`phase`); and when
the next bird comes (`bonus_timer`, the part of the bonus that is not drawn) and which row it will
turn into: its slot decides that, or in two cases what Junior does then, which counts as odds. The
random number changes nothing here and is left out.
"""

from __future__ import annotations

import numpy as np

from killscreen.dkongjr_jungle_view import FINE, HELD, _off
from killscreen.dkongjr_rules import DEATH, MOVES, SETTLE
from killscreen.dkongjr_spring_route import (
    FLOORS,
    PILLAR,
    PLATFORM_Y,
    ROPE_HIGH,
    ROPE_LOW,
    START,
    course,
    jump_ends,
    on_first_rope,
    on_springboard,
    throw_ends,
)
from killscreen.dkongjr_spring_rules import (
    BACK,
    BIRDS,
    EGG_X,
    FAR_AHEAD,
    FLIGHT_Y,
    LAYERS,
    READY,
    READY_LATER,
    SAFE_Y,
    TURN_X,
    VINE_RULES,
    clear_of_platform,
    lands_on_platform,
    rope_go,
    spot_to_wait,
)
from killscreen.dkongjr_vines import State
from killscreen.features import _part

BEGINS = 0, 4, 8, 12  # frames from now in which a jump may begin
SEEN = 4  # birds
# The parts of the view, in order, with their number of values. Checkpoints depend on the meaning
# and order of the values, and a net reads only as many as it was trained with: add new ones as a
# part at the end, and older nets still play.
PARTS = (
    ("junior", 13 + len(HELD)),
    ("moves", 3 * len(MOVES) + 1),
    ("birds", 8 * SEEN),
    ("eggs", 5 * 2),
    ("carriers", 11),
    ("floors", 5 + 2 * len(BEGINS)),
    ("platform", 2 + len(BEGINS)),
    ("ropes", 4),
)


def spring_feature_count() -> int:
    return sum(width for _, width in PARTS)


class SpringView:
    """Call `observe` with a state and the move the game was last given. Nothing is kept from one
    call to the next. The view is all zeros while Junior cannot be moved."""

    def observe(self, state: State, last: str) -> np.ndarray:
        if not on_springboard(state):
            return np.zeros(spring_feature_count(), dtype=np.float32)
        self.state, self.last = state, last
        self.x, self.y = state["junior_x"], state["junior_y"]
        self.ahead = course(state, FAR_AHEAD)
        values: list[float] = []
        for part, _ in PARTS:
            values += getattr(self, f"_{part}")()
        return np.array(values, dtype=np.float32)

    def _junior(self) -> list[float]:
        flags = ("faces_right", "on_vine", "two_vines", "jumping", "falling", "landing")
        flags += ("on_platform", "on_rope", "on_spring")
        return [
            self.x / 255,
            (232 - self.y) / 184,
            *(float(self.state[f"junior_{flag}"] > 0) for flag in flags),
            self.state["junior_wait"] / SETTLE,
            _part(self.state["bonus_left"], 80),  # 254 once it has run out
            *(float(self.last == move) for move in HELD),
        ]

    def _moves(self) -> list[float]:
        """For each move whether he can make it and how much worse it is than the best, in lives
        and in frames, then what the best is worth."""
        worth = VINE_RULES.open_worths(self.state, self.last)
        best = min(worth.values(), default=0.0)
        values: list[float] = []
        for move in MOVES:
            if move in worth:
                worse = worth[move] - best
                values += [1.0, _part(worse, DEATH), _part(worse, FINE)]
            else:
                values += [0.0, 1.0, 1.0]
        return [*values, best / 3000]

    def _birds(self) -> list[float]:
        """The nearest first, each with how far off it is and if it goes right, down or left."""
        found = [
            (self.state[f"bird_{i}_x"] - self.x, self.state[f"bird_{i}_y"] - self.y, i)
            for i in range(BIRDS)
            if self.state[f"bird_{i}_active"]
        ]
        values: list[float] = []
        for away, below, i in sorted(found, key=lambda b: abs(b[0]) + abs(b[1]))[:SEEN]:
            x, y = self.state[f"bird_{i}_x"], self.state[f"bird_{i}_y"]
            way = 1 if x == TURN_X else 0 if y <= FLIGHT_Y + 2 else 2
            values += [1.0, *_off(away, below), *(float(way == which) for which in range(3))]
        return values + [0.0] * (8 * SEEN - len(values))

    def _eggs(self) -> list[float]:
        values: list[float] = []
        for i in LAYERS:
            if self.state[f"bird_{i}_egg"]:
                below = self.state[f"bird_{i}_egg_y"] - self.y
                values += [1.0, *_off(EGG_X - self.x, below)]
            else:
                values += [0.0] * 5
        return values

    def _carriers(self) -> list[float]:
        """The platform and the first rope: how far off, and whether they go right."""
        state, ahead = self.state, self.ahead
        return [
            *_off(ahead.platform[0] - self.x, PLATFORM_Y - self.y),
            float(state["block_1_way"] == 1),
            *_off(ahead.rope[0] - self.x, state["rope_0_y"] - self.y),
            float(state["block_3_way"] == 1),
            (ROPE_LOW - state["rope_0_y"]) / (ROPE_LOW - ROPE_HIGH),
        ]

    def _floors(self) -> list[float]:
        """On the two floors below: how far he is into the stretch to jump from, and what jumps
        begun soon end on."""
        on_floor = self.y == FLOORS[START].y and not self.state["junior_jumping"]
        if not on_floor or self.x > FLOORS[PILLAR].right:
            return [0.0] * (5 + 2 * len(BEGINS))
        on_start = self.x <= FLOORS[START].right
        low, high = (READY if self.state["level"] == 2 else READY_LATER) if on_start else BACK
        ends = [throw_ends(self.x, self.ahead, begins) if on_start else None for begins in BEGINS]
        return [
            float(on_start),
            float(not on_start),
            _part(self.x - low, 12),
            _part(self.x - high, 12),
            float(not on_start and clear_of_platform(self.x, self.ahead)),
            *(float(end == thing) for end in ends for thing in ("rope", "platform")),
        ]

    def _platform(self) -> list[float]:
        """On the platform: how far off the spot to wait at is, and whether jumps begun soon catch
        the first rope."""
        if not self.state["junior_on_platform"]:
            return [0.0] * (2 + len(BEGINS))
        off = self.x - self.ahead.platform[0]
        spot = spot_to_wait(off, self.ahead)
        catches = [jump_ends(self.x, self.ahead, begins) == "rope" for begins in BEGINS]
        return [
            float(spot is not None),
            0.0 if spot is None else _part(spot - off, 12),
            *(float(catch) for catch in catches),
        ]

    def _ropes(self) -> list[float]:
        """On a rope: which one, whether to let go of it now, and how far below a safe height."""
        if not self.state["junior_on_rope"]:
            return [0.0] * 4
        first = on_first_rope(self.state)
        go = (
            rope_go(self.state, self.ahead)
            if first
            else lands_on_platform(self.x, self.y, self.ahead)
        )
        return [float(first), float(not first), float(go), _part(self.y - SAFE_Y, 12)]
