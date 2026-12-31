"""Donkey Kong's motion tables, read at run time from the user's own ROM.

The simulator and the elevator view need four short tables that the game keeps in its program
ROM. They are not in this repository: this module reads them from the `dkong` set in
`KILLSCREEN_ROM_PATH`, and tests without a ROM use the made-up ones of the synthetic scene.
"""

from __future__ import annotations

import os
import zipfile
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

ROM_SET = "dkong"
ROM_FILE = "c_5at_g.bin"
ROM_START = 0x3000  # where the file sits in the game's address space
ROM_CRC = 0xB9005AC0  # as in MAME's list for the set

# Where each table starts, and how many bytes it has.
SPRING_ARC = 0x39AA, 24
FIREBALL_BOB = 0x3A7A, 18
FIREBALL_EMERGE = 0x3AAC, 23
LIFT_STARTS = 0x3E64, 12


def tables_from(program: bytes) -> dict[str, Any]:
    """The tables out of the bytes at `ROM_START`, named as in the simulator's scenes."""

    def table(where: tuple[int, int]) -> bytes:
        start, size = where
        return program[start - ROM_START : start - ROM_START + size]

    def signed(where: tuple[int, int]) -> tuple[int, ...]:
        return tuple(memoryview(table(where)).cast("b"))

    lifts = table(LIFT_STARTS)
    return {
        "spring_arc": signed(SPRING_ARC),
        "fireball_bob": signed(FIREBALL_BOB),
        "fireball_emerge": tuple(table(FIREBALL_EMERGE)),
        "lift_starts": tuple(zip(lifts[::2], lifts[1::2], strict=True)),
    }


def _program(rom_path: str) -> bytes:
    for folder in rom_path.split(";"):
        loose = Path(folder) / ROM_SET / ROM_FILE
        if loose.is_file():
            return loose.read_bytes()
        packed = Path(folder) / f"{ROM_SET}.zip"
        if packed.is_file():
            with zipfile.ZipFile(packed) as files:
                if ROM_FILE in files.namelist():
                    return files.read(ROM_FILE)
    raise RuntimeError(f"no {ROM_FILE} of the {ROM_SET} set in KILLSCREEN_ROM_PATH ({rom_path})")


@lru_cache(maxsize=1)
def read_tables(rom_path: str | None) -> dict[str, Any]:
    if not rom_path:
        raise RuntimeError(
            "KILLSCREEN_ROM_PATH is not set. Donkey Kong's motion tables come from your own ROM."
        )
    program = _program(rom_path)
    if zlib.crc32(program) != ROM_CRC:
        raise RuntimeError(f"{ROM_FILE} in {rom_path} is not the one from MAME's {ROM_SET} set")
    return tables_from(program)


def motion_tables() -> dict[str, Any]:
    return read_tables(os.environ.get("KILLSCREEN_ROM_PATH"))


def with_tables(scene: dict[str, Any]) -> dict[str, Any]:
    """The scene as the simulator takes it: with the tables, unless it brings its own."""
    return scene if "tables" in scene else {**scene, "tables": motion_tables()}
