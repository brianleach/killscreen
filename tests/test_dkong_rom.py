"""Reading Donkey Kong's motion tables from a ROM, on made-up bytes."""

import os
import re
import subprocess
import sys
import zipfile
import zlib
from pathlib import Path

import pytest

from killscreen import dkong_rom
from killscreen.dkong_rom import read_tables, tables_from, with_tables

ROOT = Path(__file__).parents[1]
PLACES = {
    dkong_rom.SPRING_ARC: [250] * 12 + [6] * 12,
    dkong_rom.FIREBALL_BOB: [255, 0] * 9,
    dkong_rom.FIREBALL_EMERGE: list(range(100, 123)),
    dkong_rom.LIFT_STARTS: [10, 200, 10, 150, 10, 100, 20, 90, 20, 140, 20, 190],
}


def _made_up_program() -> bytes:
    program = bytearray(0x1000)
    for (start, size), values in PLACES.items():
        assert len(values) == size
        program[start - dkong_rom.ROM_START : start - dkong_rom.ROM_START + size] = bytes(values)
    return bytes(program)


@pytest.fixture
def roms(tmp_path, monkeypatch):
    """A folder with a made-up set in it, taken for the real one."""
    with zipfile.ZipFile(tmp_path / "dkong.zip", "w") as files:
        files.writestr(dkong_rom.ROM_FILE, _made_up_program())
    monkeypatch.setattr(dkong_rom, "ROM_CRC", zlib.crc32(_made_up_program()))
    read_tables.cache_clear()
    yield tmp_path
    read_tables.cache_clear()


def test_the_tables_are_read_from_their_places():
    assert tables_from(_made_up_program()) == {
        "spring_arc": (-6,) * 12 + (6,) * 12,
        "fireball_bob": (-1, 0) * 9,
        "fireball_emerge": tuple(range(100, 123)),
        "lift_starts": ((10, 200), (10, 150), (10, 100), (20, 90), (20, 140), (20, 190)),
    }


def test_the_set_is_found_packed_or_loose_in_any_folder_of_the_path(roms, tmp_path):
    expected = tables_from(_made_up_program())
    assert read_tables(f"{tmp_path / 'none'};{roms}") == expected
    read_tables.cache_clear()
    (tmp_path / "loose" / "dkong").mkdir(parents=True)
    (tmp_path / "loose" / "dkong" / dkong_rom.ROM_FILE).write_bytes(_made_up_program())
    assert read_tables(str(tmp_path / "loose")) == expected


def test_without_the_right_rom_it_says_what_to_set(roms, tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="KILLSCREEN_ROM_PATH is not set"):
        read_tables(None)
    with pytest.raises(RuntimeError, match="no c_5at_g.bin of the dkong set"):
        read_tables(str(tmp_path / "none"))
    monkeypatch.setattr(dkong_rom, "ROM_CRC", 0)
    with pytest.raises(RuntimeError, match="is not the one from MAME's dkong set"):
        read_tables(str(roms))


def test_the_games_can_be_imported_without_a_rom():
    env = {name: value for name, value in os.environ.items() if name != "KILLSCREEN_ROM_PATH"}
    subprocess.run([sys.executable, "-c", "import killscreen.env"], env=env, cwd=ROOT, check=True)


def test_a_scene_gets_the_tables_unless_it_brings_its_own(monkeypatch):
    monkeypatch.setattr(dkong_rom, "motion_tables", lambda: "from the ROM")
    assert with_tables({"name": "a"}) == {"name": "a", "tables": "from the ROM"}
    assert with_tables({"tables": "its own"}) == {"tables": "its own"}


def _spells_out(text: str, values: list[int]) -> bool:
    """Whether the numbers of `text` hold the values in order, with up to 3 others between two."""
    numbers = [int(n, 0) % 256 for n in re.findall(r"-?\b(?:0x[0-9a-fA-F]+|[1-9]\d*|0)\b", text)]
    ends = {at for at, n in enumerate(numbers) if n == values[0] % 256}
    for value in values[1:]:
        near = {at + step for at in ends for step in range(1, 5)}
        ends = {at for at in near if at < len(numbers) and numbers[at] == value % 256}
    return bool(ends)


@pytest.mark.parametrize(
    "text",
    [
        "[10, 200, 10, 150, 20, 90]",
        "Lift::new(1, 10, 200), Lift::new(1, 10, 150), Lift::new(1, 20, 90)",
        "Lift { status: 1, x: 0x0A, y: 0xC8 }, Lift { status: 1, x: 0x0A, y: 0x96 }, (20, 90)",
        "(10, -56), (10, -106), (20, 90)",
    ],
)
def test_a_table_is_found_however_it_is_written(text):
    assert _spells_out(text, [10, 200, 10, 150, 20, 90])
    assert not _spells_out(text, [10, 200, 10, 151, 20, 90])


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
def test_none_of_the_tables_is_written_in_the_repository():
    tables = read_tables(os.environ["KILLSCREEN_ROM_PATH"])
    lifts = tables["lift_starts"]
    wanted = [list(tables[name]) for name in tables if name != "lift_starts"]
    wanted += [[value for lift in lifts for value in lift], [y for _, y in lifts]]
    kinds = "*.py", "*.rs", "*.json", "*.toml", "*.md", "*.html"
    names = subprocess.check_output(["git", "ls-files", *kinds], cwd=ROOT)
    found = [
        name
        for name in names.decode().split()
        if any(_spells_out((ROOT / name).read_text(), values) for values in wanted)
    ]
    assert not found
