"""Game definition format: load and validate a games/*.toml file.

A game definition is data: MAME set name, input map, action set, RAM field
layout, start sequence, reward weights, and done conditions.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_ENCODINGS = {"binary", "bcd"}
_ORDERS = {"little", "big"}
_OPS = {"==", "!=", "<", "<=", ">", ">="}
_ROTATIONS = {0, 90, 180, 270}
_ROM_NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")
_REWARD_KEYS = {
    "score_scale",
    "dot_eaten",
    "ghost_eaten",
    "death_penalty",
    "level_clear_bonus",
    "time_penalty",
    "potential_field",
    "potential_scale",
    "dot_distance_scale",
}


class GameDefError(ValueError):
    """Raised when a game definition file is malformed."""


@dataclass(frozen=True)
class TotalByField:
    """A total that depends on another field: `values` by that field, counted from 0."""

    field: str
    values: tuple[int, ...]
    # Past the end of `values`, the last `repeat` of them come round again.
    repeat: int

    def at(self, index: int) -> int:
        past = index - len(self.values)
        return self.values[index if past < 0 else past % self.repeat - self.repeat]


@dataclass(frozen=True)
class FieldSpec:
    address: int
    size: int = 1
    encoding: str = "binary"
    order: str = "little"
    # The field is this minus what is in RAM. GameDef.decode_state applies a TotalByField.
    complement: int | TotalByField | None = None
    # Keeps only these bits, moved down so that the lowest one kept is bit 0.
    mask: int | None = None
    # Added to the stored number, which wraps at the field's size: with 1, a count that ends
    # by going below zero (0xFF) reads 0 instead.
    add: int = 0
    # False leaves the field out of the pixels+ram vector, whose length is fixed by what older
    # checkpoints were trained on.
    feature: bool = True

    def read_specs(self) -> list[tuple[int, int]]:
        return [(self.address + i, 1) for i in range(self.size)]

    def decode(self, raw: Sequence[int]) -> int:
        if len(raw) != self.size:
            raise ValueError(f"expected {self.size} bytes, got {len(raw)}")
        ordered = raw if self.order == "big" else list(reversed(raw))
        if self.encoding == "bcd":
            value = 0
            for b in ordered:
                value = value * 100 + (b >> 4) * 10 + (b & 0x0F)
        else:
            value = 0
            for b in ordered:
                value = (value << 8) | b
            if self.add:
                value = (value + self.add) % 256**self.size
        if self.mask is not None:
            value = (value & self.mask) // (self.mask & -self.mask)
        if self.complement is not None and not isinstance(self.complement, TotalByField):
            value = self.complement - value
        return value


@dataclass(frozen=True)
class SumSpec:
    """A value the game keeps in pieces: each piece times its weight, added up."""

    parts: tuple[tuple[FieldSpec, int], ...]

    @property
    def size(self) -> int:
        return sum(field.size for field, _ in self.parts)

    def read_specs(self) -> list[tuple[int, int]]:
        return [spec for field, _ in self.parts for spec in field.read_specs()]

    def decode(self, raw: Sequence[int]) -> int:
        value = 0
        pos = 0
        for field, weight in self.parts:
            value += weight * field.decode(raw[pos : pos + field.size])
            pos += field.size
        return value


@dataclass(frozen=True)
class GhostSpec:
    name: str
    x: FieldSpec
    y: FieldSpec
    state: FieldSpec
    frightened: FieldSpec | None = None


@dataclass(frozen=True)
class ActionSpec:
    name: str
    inputs: tuple[str, ...]
    # Counts per frame to turn each analog axis by, for as long as the action is held.
    axes: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class StartSpec:
    boot_frames: int = 0
    coin_frames: int = 0
    coin_gap_frames: int = 0
    start_frames: int = 0
    ready_frames: int = 0
    # The env's random start delay is spent before the start press instead of after it,
    # for games that are live at once and set up differently from one frame to the next.
    delay_before_start: bool = False


@dataclass(frozen=True)
class BlankRom:
    """A device ROM nobody supplies: MAME gets `size` zero bytes as `set`/`file`."""

    set: str
    file: str
    size: int


@dataclass(frozen=True)
class RewardSpec:
    score_scale: float = 0.0
    dot_eaten: float = 0.0
    ghost_eaten: float = 0.0
    death_penalty: float = 0.0
    level_clear_bonus: float = 0.0
    time_penalty: float = 0.0
    # Potential-based shaping: scale * (potential(cur) - potential(prev)) for a
    # state field (e.g. potential_field="mario_y", potential_scale=-1 rewards
    # climbing, since Y grows downward). Zero keeps reward unshaped.
    potential_field: str | None = None
    potential_scale: float = 0.0
    # Paid per tile closer to the nearest dot, and charged per tile further away.
    # KillscreenEnv measures the distance from the [text] tilemap.
    dot_distance_scale: float = 0.0


@dataclass(frozen=True)
class PracticeSpec:
    """Save points for practice starts: when `field` drops to each `save_at` value."""

    field: str
    save_at: tuple[int, ...]


@dataclass(frozen=True)
class TextSpec:
    """Text observation: maze grid from video RAM plus actor positions."""

    grid_address: int
    grid_stride: int
    grid_width: int
    grid_height: int
    grid_row_offset: int
    dot_tile: int
    dot_glyph: str
    energizer_tile: int
    energizer_glyph: str
    empty_tile: int
    empty_glyph: str
    extra_empty_tiles: tuple[int, ...]
    wall_glyph: str
    pacman_glyph: str
    ghost_glyphs: dict[str, str]
    eyes_glyph: str
    frightened_lowercase: bool
    tile_x_offset: int
    tile_y_offset: int

    @property
    def vram_bytes(self) -> int:
        return self.grid_stride * self.grid_width


@dataclass(frozen=True)
class DoneCondition:
    field: str
    op: str
    value: int

    def is_done(self, state: dict[str, int]) -> bool:
        actual = state[self.field]
        if self.op == "==":
            return actual == self.value
        if self.op == "!=":
            return actual != self.value
        if self.op == "<":
            return actual < self.value
        if self.op == "<=":
            return actual <= self.value
        if self.op == ">":
            return actual > self.value
        return actual >= self.value


@dataclass(frozen=True)
class GameDef:
    schema_version: int
    name: str
    mame_set: str
    display_name: str
    screen_rotation: int
    level_offset: int
    # How many of what `level` counts make one level on the screen: Q*bert counts rounds.
    rounds_per_level: int
    inputs: dict[str, tuple[str, str]]
    actions: tuple[ActionSpec, ...]
    ram: dict[str, FieldSpec | SumSpec]
    ghosts: tuple[GhostSpec, ...]
    start: StartSpec
    reward: RewardSpec
    done: tuple[DoneCondition, ...]
    blank_roms: tuple[BlankRom, ...]
    axes: dict[str, tuple[str, str]]
    # State keys KillscreenEnv adds: how often each condition has become true since reset.
    counters: dict[str, DoneCondition]
    # The machine no longer runs the game: KillscreenEnv ends the episode without reading on.
    broken: tuple[DoneCondition, ...]
    text: TextSpec | None = None
    practice: PracticeSpec | None = None
    # When all of these hold the player can act; for KillscreenEnv(until_ready=True).
    ready: tuple[DoneCondition, ...] = ()

    def action_names(self) -> list[str]:
        return [a.name for a in self.actions]

    def action_input_string(self, action: str) -> str:
        for spec in self.actions:
            if spec.name == action:
                tokens = [*spec.inputs, *(f"{axis}:{turn}" for axis, turn in spec.axes)]
                return "+".join(tokens) or "noop"
        raise KeyError(f"unknown action {action!r}")

    def _layout(self) -> list[tuple[str, FieldSpec | SumSpec]]:
        layout = list(self.ram.items())
        for g in self.ghosts:
            layout.append((f"{g.name}_x", g.x))
            layout.append((f"{g.name}_y", g.y))
            layout.append((f"{g.name}_state", g.state))
            if g.frightened is not None:
                layout.append((f"{g.name}_frightened", g.frightened))
        return layout

    def feature_fields(self) -> list[tuple[str, FieldSpec | SumSpec]]:
        """The fields the pixels+ram vector holds, in its order."""
        return [
            (key, field)
            for key, field in self._layout()
            if not isinstance(field, FieldSpec) or field.feature
        ]

    def state_keys(self) -> list[str]:
        return [key for key, _ in self._layout()]

    def read_specs(self) -> tuple[list[tuple[int, int]], list[tuple[str, int]]]:
        """Flatten every state field into byte reads.

        Returns (byte read specs, [(state key, offset into read values)]).
        """
        reads: list[tuple[int, int]] = []
        offsets: list[tuple[str, int]] = []
        for key, field in self._layout():
            offsets.append((key, len(reads)))
            reads.extend(field.read_specs())
        return reads, offsets

    def decode_state(self, values: Sequence[int]) -> dict[str, int]:
        state: dict[str, int] = {}
        layout = self._layout()
        pos = 0
        for key, field in layout:
            raw = values[pos : pos + field.size]
            pos += field.size
            state[key] = field.decode(raw)
        for key, total in self._totals:
            state[key] = total.at(state[total.field]) - state[key]
        return state

    @cached_property
    def _totals(self) -> tuple[tuple[str, TotalByField], ...]:
        """Found once: decode_state runs every step, mostly for games that have none."""
        return tuple(
            (key, field.complement)
            for key, field in self.ram.items()
            if isinstance(field, FieldSpec) and isinstance(field.complement, TotalByField)
        )

    def is_done(self, state: dict[str, int]) -> bool:
        return any(cond.is_done(state) for cond in self.done)

    def is_ready(self, state: dict[str, int]) -> bool:
        return all(cond.is_done(state) for cond in self.ready)


def _fail(path: Path, msg: str) -> GameDefError:
    return GameDefError(f"{path}: {msg}")


def _parse_total(path: Path, where: str, table: dict[str, Any]) -> TotalByField:
    if set(table) != {"field", "values", "repeat"}:
        raise _fail(path, f"{where} must have field, values and repeat")
    field, values, repeat = table["field"], table["values"], table["repeat"]
    if not isinstance(field, str):
        raise _fail(path, f"{where}.field must be a string")
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in values)
    ):
        raise _fail(path, f"{where}.values must be a list of non-negative integers")
    if not isinstance(repeat, int) or isinstance(repeat, bool) or not 1 <= repeat <= len(values):
        raise _fail(path, f"{where}.repeat must be an integer in 1..{len(values)}")
    return TotalByField(field, tuple(values), repeat)


def _parse_field(path: Path, where: str, table: Any) -> FieldSpec:
    if not isinstance(table, dict):
        raise _fail(path, f"{where} must be a table")
    known = {"address", "size", "encoding", "order", "complement", "mask", "add", "feature"}
    unknown = set(table) - known
    if unknown:
        raise _fail(path, f"{where} has unknown keys: {sorted(unknown)}")
    address = table.get("address")
    if not isinstance(address, int) or isinstance(address, bool) or address < 0:
        raise _fail(path, f"{where}.address must be a non-negative integer")
    size = table.get("size", 1)
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= 4:
        raise _fail(path, f"{where}.size must be an integer in 1..4")
    encoding = table.get("encoding", "binary")
    if encoding not in _ENCODINGS:
        raise _fail(path, f"{where}.encoding must be one of {sorted(_ENCODINGS)}")
    order = table.get("order", "little")
    if order not in _ORDERS:
        raise _fail(path, f"{where}.order must be one of {sorted(_ORDERS)}")
    complement = table.get("complement")
    if complement is not None and (
        not isinstance(complement, int) or isinstance(complement, bool) or complement < 0
    ):
        raise _fail(path, f"{where}.complement must be a non-negative integer")
    mask = table.get("mask")
    if mask is not None:
        if encoding == "bcd":
            raise _fail(path, f"{where}.mask does not work with bcd")
        if not isinstance(mask, int) or isinstance(mask, bool) or not 0 < mask < 256**size:
            raise _fail(path, f"{where}.mask must be a positive integer that fits the size")
    add = table.get("add", 0)
    if not isinstance(add, int) or isinstance(add, bool) or not 0 <= add < 256**size:
        raise _fail(path, f"{where}.add must be a non-negative integer that fits the size")
    if add and (encoding == "bcd" or mask is not None):
        raise _fail(path, f"{where}.add does not work with bcd or mask")
    feature = table.get("feature", True)
    if not isinstance(feature, bool):
        raise _fail(path, f"{where}.feature must be true or false")
    return FieldSpec(
        address=address,
        size=size,
        encoding=encoding,
        order=order,
        complement=complement,
        mask=mask,
        add=add,
        feature=feature,
    )


def _parse_ram(path: Path, where: str, table: Any) -> FieldSpec | SumSpec:
    if isinstance(table, dict) and isinstance(table.get("complement"), dict):
        total = _parse_total(path, f"{where}.complement", table["complement"])
        rest = {k: v for k, v in table.items() if k != "complement"}
        return replace(_parse_field(path, where, rest), complement=total)
    if not isinstance(table, dict) or "sum" not in table:
        return _parse_field(path, where, table)
    if set(table) != {"sum"}:
        raise _fail(path, f"{where} takes no other keys next to sum")
    if not isinstance(table["sum"], list) or not table["sum"]:
        raise _fail(path, f"{where}.sum must be a non-empty array")
    parts = []
    for i, entry in enumerate(table["sum"]):
        if not isinstance(entry, dict):
            raise _fail(path, f"{where}.sum[{i}] must be a table")
        weight = entry.get("weight", 1)
        if not isinstance(weight, int) or isinstance(weight, bool) or weight < 1:
            raise _fail(path, f"{where}.sum[{i}].weight must be a positive integer")
        rest = {k: v for k, v in entry.items() if k != "weight"}
        parts.append((_parse_field(path, f"{where}.sum[{i}]", rest), weight))
    return SumSpec(tuple(parts))


def _parse_ports(path: Path, section: str, table: Any) -> dict[str, tuple[str, str]]:
    if not isinstance(table, dict):
        raise _fail(path, f"[{section}] must be a table")
    for token, spec in table.items():
        if (
            not isinstance(spec, list)
            or len(spec) != 2
            or not all(isinstance(s, str) for s in spec)
        ):
            raise _fail(path, f"[{section}].{token} must be [port, field]")
    return {token: (port, name) for token, (port, name) in table.items()}


def _parse_condition(path: Path, where: str, entry: Any, state_keys: set[str]) -> DoneCondition:
    if not isinstance(entry, dict):
        raise _fail(path, f"{where} must be a table")
    unknown = set(entry) - {"field", "op", "value"}
    if unknown:
        raise _fail(path, f"{where} has unknown keys: {sorted(unknown)}")
    if entry.get("field") not in state_keys:
        raise _fail(path, f"{where}.field {entry.get('field')!r} is not a RAM field")
    if entry.get("op") not in _OPS:
        raise _fail(path, f"{where}.op must be one of {sorted(_OPS)}")
    value = entry.get("value")
    if not isinstance(value, int) or isinstance(value, bool):
        raise _fail(path, f"{where}.value must be an integer")
    return DoneCondition(**entry)


def load_game(path: str | Path) -> GameDef:
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise _fail(path, f"invalid TOML: {exc}") from exc

    version = raw.get("schema_version")
    if version != SCHEMA_VERSION:
        raise _fail(path, f"schema_version must be {SCHEMA_VERSION}, got {version!r}")

    game = raw.get("game")
    if not isinstance(game, dict):
        raise _fail(path, "missing [game] table")
    name = game.get("name")
    mame_set = game.get("mame_set")
    if not isinstance(name, str) or not name:
        raise _fail(path, "[game].name must be a non-empty string")
    if not isinstance(mame_set, str) or not mame_set:
        raise _fail(path, "[game].mame_set must be a non-empty string")
    display_name = game.get("display_name", name)
    if not isinstance(display_name, str):
        raise _fail(path, "[game].display_name must be a string")
    rotation = game.get("screen_rotation", 0)
    if rotation not in _ROTATIONS:
        raise _fail(path, f"[game].screen_rotation must be one of {sorted(_ROTATIONS)}")
    level_offset = game.get("level_offset", 1)
    if not isinstance(level_offset, int) or isinstance(level_offset, bool) or level_offset < 0:
        raise _fail(path, "[game].level_offset must be a non-negative integer")
    rounds_per_level = game.get("rounds_per_level", 1)
    if (
        not isinstance(rounds_per_level, int)
        or isinstance(rounds_per_level, bool)
        or rounds_per_level < 1
    ):
        raise _fail(path, "[game].rounds_per_level must be a positive integer")
    unknown = set(game) - {
        "name",
        "mame_set",
        "display_name",
        "screen_rotation",
        "level_offset",
        "rounds_per_level",
    }
    if unknown:
        raise _fail(path, f"[game] has unknown keys: {sorted(unknown)}")

    inputs = _parse_ports(path, "inputs", raw.get("inputs", {}))
    axes = _parse_ports(path, "axes", raw.get("axes", {}))
    if set(inputs) & set(axes):
        raise _fail(path, f"in both [inputs] and [axes]: {sorted(set(inputs) & set(axes))}")

    actions_raw = raw.get("actions")
    if not isinstance(actions_raw, list) or not actions_raw:
        raise _fail(path, "[[actions]] must be a non-empty array")
    actions: list[ActionSpec] = []
    seen_actions: set[str] = set()
    for i, entry in enumerate(actions_raw):
        if not isinstance(entry, dict):
            raise _fail(path, f"actions[{i}] must be a table")
        action_name = entry.get("name")
        if not isinstance(action_name, str) or not action_name:
            raise _fail(path, f"actions[{i}].name must be a non-empty string")
        if action_name in seen_actions:
            raise _fail(path, f"duplicate action name {action_name!r}")
        seen_actions.add(action_name)
        tokens = entry.get("inputs", [])
        if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
            raise _fail(path, f"actions[{i}].inputs must be a list of strings")
        for token in tokens:
            if token not in inputs:
                raise _fail(path, f"action {action_name!r} uses unknown input {token!r}")
        turns = entry.get("axes", {})
        if not isinstance(turns, dict):
            raise _fail(path, f"actions[{i}].axes must be a table")
        for axis, turn in turns.items():
            if axis not in axes:
                raise _fail(path, f"action {action_name!r} uses unknown axis {axis!r}")
            if not isinstance(turn, int) or isinstance(turn, bool) or turn == 0:
                raise _fail(path, f"actions[{i}].axes.{axis} must be a nonzero integer")
        unknown = set(entry) - {"name", "inputs", "axes"}
        if unknown:
            raise _fail(path, f"actions[{i}] has unknown keys: {sorted(unknown)}")
        actions.append(ActionSpec(action_name, tuple(tokens), tuple(turns.items())))

    ram_raw = raw.get("ram")
    if not isinstance(ram_raw, dict) or not ram_raw:
        raise _fail(path, "missing [ram] table")
    ram = {key: _parse_ram(path, f"ram.{key}", val) for key, val in ram_raw.items()}

    # Record arrays: count copies of a struct at base + i * stride. Expands to
    # ram fields named <name>_<index>_<field>.
    records_raw = raw.get("ram_records", [])
    if not isinstance(records_raw, list):
        raise _fail(path, "[[ram_records]] must be an array")
    for i, entry in enumerate(records_raw):
        where = f"ram_records[{i}]"
        if not isinstance(entry, dict):
            raise _fail(path, f"{where} must be a table")
        unknown = set(entry) - {"name", "base", "count", "stride", "fields"}
        if unknown:
            raise _fail(path, f"{where} has unknown keys: {sorted(unknown)}")
        rname = entry.get("name")
        if not isinstance(rname, str) or not rname:
            raise _fail(path, f"{where}.name must be a non-empty string")
        base = entry.get("base")
        count = entry.get("count")
        stride = entry.get("stride")
        for key, value in (("base", base), ("count", count), ("stride", stride)):
            if not isinstance(value, int) or isinstance(value, bool):
                raise _fail(path, f"{where}.{key} must be an integer")
        if base < 0 or count < 1 or stride < 1:
            raise _fail(path, f"{where} needs base >= 0, count >= 1, stride >= 1")
        fields = entry.get("fields")
        if not isinstance(fields, dict) or not fields:
            raise _fail(path, f"{where}.fields must be a non-empty table")
        for fname, ftable in fields.items():
            if not isinstance(ftable, dict) or "offset" not in ftable:
                raise _fail(path, f"{where}.fields.{fname} needs an offset")
            offset = ftable["offset"]
            if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
                raise _fail(path, f"{where}.fields.{fname}.offset must be a non-negative integer")
            if offset >= stride:
                raise _fail(path, f"{where}.fields.{fname}.offset must be < stride")
            for idx in range(count):
                spec = {k: v for k, v in ftable.items() if k != "offset"}
                spec["address"] = base + idx * stride + offset
                ram[f"{rname}_{idx}_{fname}"] = _parse_field(path, f"{where}[{idx}].{fname}", spec)

    for key, field in ram.items():
        if isinstance(field, FieldSpec) and isinstance(field.complement, TotalByField):
            by = ram.get(field.complement.field)
            if not isinstance(by, FieldSpec) or isinstance(by.complement, TotalByField):
                raise _fail(path, f"ram.{key}.complement.field must be a plain RAM field")

    ghosts_raw = raw.get("ghosts", [])
    if not isinstance(ghosts_raw, list):
        raise _fail(path, "[[ghosts]] must be an array")
    ghosts: list[GhostSpec] = []
    seen_ghosts: set[str] = set()
    for i, entry in enumerate(ghosts_raw):
        if not isinstance(entry, dict):
            raise _fail(path, f"ghosts[{i}] must be a table")
        gname = entry.get("name")
        if not isinstance(gname, str) or not gname:
            raise _fail(path, f"ghosts[{i}].name must be a non-empty string")
        if gname in seen_ghosts:
            raise _fail(path, f"duplicate ghost name {gname!r}")
        seen_ghosts.add(gname)
        unknown = set(entry) - {"name", "x", "y", "state", "frightened"}
        if unknown:
            raise _fail(path, f"ghosts[{i}] has unknown keys: {sorted(unknown)}")
        frightened = (
            _parse_field(path, f"ghosts[{i}].frightened", entry["frightened"])
            if "frightened" in entry
            else None
        )
        ghosts.append(
            GhostSpec(
                name=gname,
                x=_parse_field(path, f"ghosts[{i}].x", entry.get("x")),
                y=_parse_field(path, f"ghosts[{i}].y", entry.get("y")),
                state=_parse_field(path, f"ghosts[{i}].state", entry.get("state")),
                frightened=frightened,
            )
        )

    start_raw = raw.get("start", {})
    if not isinstance(start_raw, dict):
        raise _fail(path, "[start] must be a table")
    unknown = set(start_raw) - {
        "boot_frames",
        "coin_frames",
        "coin_gap_frames",
        "start_frames",
        "ready_frames",
        "delay_before_start",
    }
    if unknown:
        raise _fail(path, f"[start] has unknown keys: {sorted(unknown)}")
    for key, value in start_raw.items():
        if key == "delay_before_start":
            if not isinstance(value, bool):
                raise _fail(path, f"[start].{key} must be true or false")
            continue
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise _fail(path, f"[start].{key} must be a non-negative integer")
    start = StartSpec(**start_raw)

    reward_raw = raw.get("reward", {})
    if not isinstance(reward_raw, dict):
        raise _fail(path, "[reward] must be a table")
    unknown = set(reward_raw) - _REWARD_KEYS
    if unknown:
        raise _fail(path, f"[reward] has unknown keys: {sorted(unknown)}")
    for key, value in reward_raw.items():
        if key == "potential_field":
            if not isinstance(value, str) or not value:
                raise _fail(path, "[reward].potential_field must be a non-empty string")
            continue
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise _fail(path, f"[reward].{key} must be a number")
    reward = RewardSpec(**reward_raw)

    done_raw = raw.get("done", [])
    if not isinstance(done_raw, list):
        raise _fail(path, "[[done]] must be an array")
    state_keys = set(ram) | {
        f"{g.name}_{attr}" for g in ghosts for attr in ("x", "y", "state", "frightened")
    }
    if reward.potential_field is not None and reward.potential_field not in state_keys:
        raise _fail(path, f"[reward].potential_field {reward.potential_field!r} is not a RAM field")
    done = [
        _parse_condition(path, f"done[{i}]", entry, state_keys) for i, entry in enumerate(done_raw)
    ]
    several: dict[str, tuple[DoneCondition, ...]] = {}
    for key in ("broken", "ready"):
        entries = raw.get(key, [])
        if not isinstance(entries, list):
            raise _fail(path, f"[[{key}]] must be an array")
        several[key] = tuple(
            _parse_condition(path, f"{key}[{i}]", entry, state_keys)
            for i, entry in enumerate(entries)
        )
    counters_raw = raw.get("counters", {})
    if not isinstance(counters_raw, dict):
        raise _fail(path, "[counters] must be a table")
    repeated = sorted(set(counters_raw) & state_keys)
    if repeated:
        raise _fail(path, f"[counters] repeats RAM fields: {repeated}")
    counters = {
        key: _parse_condition(path, f"counters.{key}", entry, state_keys)
        for key, entry in counters_raw.items()
    }

    text = _parse_text(path, raw.get("text"), [g.name for g in ghosts])
    practice = _parse_practice(path, raw.get("practice"), state_keys)

    return GameDef(
        schema_version=version,
        name=name,
        mame_set=mame_set,
        display_name=display_name,
        screen_rotation=rotation,
        level_offset=level_offset,
        rounds_per_level=rounds_per_level,
        inputs=inputs,
        actions=tuple(actions),
        ram=ram,
        ghosts=tuple(ghosts),
        start=start,
        reward=reward,
        done=tuple(done),
        blank_roms=_parse_blank_roms(path, raw.get("blank_roms", [])),
        axes=axes,
        counters=counters,
        broken=several["broken"],
        text=text,
        practice=practice,
        ready=several["ready"],
    )


def _parse_blank_roms(path: Path, raw: Any) -> tuple[BlankRom, ...]:
    if not isinstance(raw, list):
        raise _fail(path, "[[blank_roms]] must be an array")
    roms = []
    for i, entry in enumerate(raw):
        where = f"blank_roms[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"set", "file", "size"}:
            raise _fail(path, f"{where} must be a table with exactly set, file and size")
        for key in ("set", "file"):
            # The bridge makes a path of these, which must stay in its temp folder.
            if not isinstance(entry[key], str) or not _ROM_NAME.fullmatch(entry[key]):
                raise _fail(path, f"{where}.{key} must be a plain file name")
        size = entry["size"]
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise _fail(path, f"{where}.size must be a positive integer")
        roms.append(BlankRom(**entry))
    return tuple(roms)


def _parse_practice(path: Path, raw: Any, state_keys: set[str]) -> PracticeSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"field", "save_at"}:
        raise _fail(path, "[practice] must be a table with exactly field and save_at")
    if raw["field"] not in state_keys:
        raise _fail(path, f"[practice].field {raw['field']!r} is not a RAM field")
    save_at = raw["save_at"]
    if (
        not isinstance(save_at, list)
        or not save_at
        or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in save_at)
    ):
        raise _fail(path, "[practice].save_at must be a non-empty list of positive integers")
    return PracticeSpec(field=raw["field"], save_at=tuple(save_at))


_TEXT_INT_KEYS = (
    "grid_address",
    "grid_stride",
    "grid_width",
    "grid_height",
    "grid_row_offset",
    "dot_tile",
    "energizer_tile",
    "empty_tile",
    "tile_x_offset",
    "tile_y_offset",
)
_TEXT_GLYPH_KEYS = (
    "dot_glyph",
    "energizer_glyph",
    "empty_glyph",
    "wall_glyph",
    "pacman_glyph",
    "eyes_glyph",
)


def _parse_text(path: Path, table: Any, ghost_names: list[str]) -> TextSpec | None:
    if table is None:
        return None
    if not isinstance(table, dict):
        raise _fail(path, "[text] must be a table")
    allowed = (
        set(_TEXT_INT_KEYS)
        | set(_TEXT_GLYPH_KEYS)
        | {"ghost_glyphs", "frightened_lowercase", "extra_empty_tiles"}
    )
    unknown = set(table) - allowed
    if unknown:
        raise _fail(path, f"[text] has unknown keys: {sorted(unknown)}")
    missing = (set(_TEXT_INT_KEYS) | set(_TEXT_GLYPH_KEYS) | {"ghost_glyphs"}) - set(table)
    if missing:
        raise _fail(path, f"[text] missing keys: {sorted(missing)}")
    for key in _TEXT_INT_KEYS:
        value = table[key]
        if not isinstance(value, int) or isinstance(value, bool):
            raise _fail(path, f"[text].{key} must be an integer")
    for key in ("grid_stride", "grid_width", "grid_height"):
        if table[key] < 1:
            raise _fail(path, f"[text].{key} must be >= 1")
    if table["grid_address"] < 0:
        raise _fail(path, "[text].grid_address must be >= 0")
    if (
        table["grid_row_offset"] < 0
        or table["grid_row_offset"] + table["grid_height"] > table["grid_stride"]
    ):
        raise _fail(path, "[text] grid rows must fit within grid_stride")
    for key in _TEXT_GLYPH_KEYS:
        glyph = table[key]
        if not isinstance(glyph, str) or len(glyph) != 1:
            raise _fail(path, f"[text].{key} must be a single character")
    ghost_glyphs = table["ghost_glyphs"]
    if not isinstance(ghost_glyphs, dict) or set(ghost_glyphs) != set(ghost_names):
        raise _fail(path, f"[text].ghost_glyphs must map every ghost: {ghost_names}")
    for gname, glyph in ghost_glyphs.items():
        if not isinstance(glyph, str) or len(glyph) != 1:
            raise _fail(path, f"[text].ghost_glyphs.{gname} must be a single character")
    frightened = table.get("frightened_lowercase", True)
    if not isinstance(frightened, bool):
        raise _fail(path, "[text].frightened_lowercase must be a boolean")
    extra_empty = table.get("extra_empty_tiles", [])
    if not isinstance(extra_empty, list) or not all(
        isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 255 for v in extra_empty
    ):
        raise _fail(path, "[text].extra_empty_tiles must be a list of byte values")
    return TextSpec(
        grid_address=table["grid_address"],
        grid_stride=table["grid_stride"],
        grid_width=table["grid_width"],
        grid_height=table["grid_height"],
        grid_row_offset=table["grid_row_offset"],
        dot_tile=table["dot_tile"],
        dot_glyph=table["dot_glyph"],
        energizer_tile=table["energizer_tile"],
        energizer_glyph=table["energizer_glyph"],
        empty_tile=table["empty_tile"],
        empty_glyph=table["empty_glyph"],
        extra_empty_tiles=tuple(extra_empty),
        wall_glyph=table["wall_glyph"],
        pacman_glyph=table["pacman_glyph"],
        ghost_glyphs=dict(ghost_glyphs),
        eyes_glyph=table["eyes_glyph"],
        frightened_lowercase=frightened,
        tile_x_offset=table["tile_x_offset"],
        tile_y_offset=table["tile_y_offset"],
    )
