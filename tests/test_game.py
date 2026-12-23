from pathlib import Path

import pytest

from killscreen.game import BlankRom, FieldSpec, GameDefError, load_game

FIXTURE = Path(__file__).parent / "fixtures" / "dummy.toml"


def test_loads_valid_definition():
    game = load_game(FIXTURE)
    assert game.name == "dummy"
    assert game.mame_set == "dummy"
    assert game.screen_rotation == 90
    assert game.action_names() == ["noop", "up", "down"]
    assert game.action_input_string("noop") == "noop"
    assert game.action_input_string("up") == "up"
    assert game.inputs["start"] == (":IN1", "1 Player Start")
    assert game.start.boot_frames == 10
    assert len(game.ghosts) == 1


def test_decode_state_round_trip():
    game = load_game(FIXTURE)
    reads, offsets = game.read_specs()
    assert len(offsets) == len(game.state_keys())
    # Build a fake byte image at the read positions.
    values = [0] * len(reads)
    # score: 0x00 0x12 0x34 (BCD big) -> 1234
    score_off = dict(offsets)["score"]
    values[score_off : score_off + 3] = [0x00, 0x12, 0x34]
    # dots_remaining: 16-bit little -> 0x1234
    dots_off = dict(offsets)["dots_remaining"]
    values[dots_off : dots_off + 2] = [0x34, 0x12]
    # counter: 16-bit big -> 0x1234
    counter_off = dict(offsets)["counter"]
    values[counter_off : counter_off + 2] = [0x12, 0x34]
    blinky_x_off = dict(offsets)["blinky_x"]
    values[blinky_x_off] = 0x42

    state = game.decode_state(values)
    assert state["score"] == 1234
    assert state["dots_remaining"] == 0x1234
    assert state["counter"] == 0x1234
    assert state["blinky_x"] == 0x42


def test_decode_bcd():
    assert FieldSpec(0, 3, encoding="bcd", order="big").decode([0x00, 0x12, 0x34]) == 1234
    assert FieldSpec(0, 3, encoding="bcd", order="big").decode([0x99, 0x99, 0x90]) == 999990
    assert FieldSpec(0, 3, encoding="bcd", order="little").decode([0x34, 0x12, 0x00]) == 1234
    assert FieldSpec(0, 3, encoding="bcd", order="little").decode([0x00, 0x30, 0x00]) == 3000


def test_complement_field():
    field = FieldSpec(0, 1, complement=244)
    assert field.decode([0]) == 244
    assert field.decode([244]) == 0
    assert field.decode([10]) == 234


def test_mask_keeps_bits_and_moves_them_down():
    field = FieldSpec(0, 1, mask=0xE6)
    assert field.decode([0x19]) == 0
    assert field.decode([0x25]) == 0x12
    assert field.decode([0xFF]) == 0x73
    assert FieldSpec(0, 2, mask=0x0100).decode([0xFF, 0xFD]) == 1


def test_decode_binary_orders():
    assert FieldSpec(0, 2, order="little").decode([0x34, 0x12]) == 0x1234
    assert FieldSpec(0, 2, order="big").decode([0x12, 0x34]) == 0x1234
    assert FieldSpec(0, 1).decode([0x7F]) == 0x7F


def test_done_conditions():
    game = load_game(FIXTURE)
    state = {k: 1 for k in game.state_keys()}
    state["lives"] = 1
    assert not game.is_done(state)
    state["lives"] = 0
    assert game.is_done(state)


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "game.toml"
    p.write_text(text)
    return p


BASE = FIXTURE.read_text()


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ("schema_version = 1", "schema_version = 2", "schema_version"),
        ('mame_set = "dummy"', 'mame_set = ""', "mame_set"),
        ("screen_rotation = 90", "screen_rotation = 45", "screen_rotation"),
        ('inputs = ["up"]', 'inputs = ["bogus"]', "unknown input"),
        ('encoding = "bcd"', 'encoding = "hex"', "encoding"),
        ("size = 3, encoding", "size = 9, encoding", "size"),
        ("time_penalty = -0.001", "bogus = 1.0", "unknown keys"),
        ('field = "lives"', 'field = "nope"', "not a RAM field"),
        ('op = "=="', 'op = "=>"', "op must be"),
        ('value = 0', 'value = "zero"', "value must be"),
        ('encoding = "bcd"', 'encoding = "bcd", mask = 1', "mask does not work with bcd"),
        ("address = 0x110 }", "address = 0x110, mask = 0 }", "mask must be a positive"),
        ("address = 0x110 }", "address = 0x110, mask = 256 }", "mask must be a positive"),
        ("address = 0x110 }", 'address = 0x110, mask = "1" }', "mask must be a positive"),
    ],
)
def test_rejects_invalid_definitions(tmp_path, old, new, match):
    text = BASE.replace(old, new)
    assert text != BASE
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, text))


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ('field = "nope"\nsave_at = [5]', "not a RAM field"),
        ('field = "lives"\nsave_at = []', "save_at"),
        ('field = "lives"\nsave_at = [0]', "save_at"),
        ('field = "lives"', "exactly field and save_at"),
    ],
)
def test_rejects_invalid_practice_section(tmp_path, section, match):
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, BASE + "\n[practice]\n" + section + "\n"))


def test_loads_blank_roms(tmp_path):
    assert load_game(FIXTURE).blank_roms == ()
    text = BASE + '\n[[blank_roms]]\nset = "chip"\nfile = "a.bin"\nsize = 16\n'
    assert load_game(_write(tmp_path, text)).blank_roms == (BlankRom("chip", "a.bin", 16),)


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ('set = "chip"\nfile = "a.bin"', "exactly set, file and size"),
        ('set = "../chip"\nfile = "a.bin"\nsize = 16', "set must be a plain file name"),
        ('set = ".."\nfile = "a.bin"\nsize = 16', "set must be a plain file name"),
        ('set = "chip"\nfile = "/tmp/a.bin"\nsize = 16', "file must be a plain file name"),
        ('set = "chip"\nfile = "a.bin"\nsize = 0', "size must be a positive integer"),
    ],
)
def test_rejects_invalid_blank_roms(tmp_path, section, match):
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, BASE + "\n[[blank_roms]]\n" + section + "\n"))


@pytest.mark.parametrize(
    ("value", "match"),
    [("3", "must be an array"), ("[3]", "must be a table with exactly")],
)
def test_rejects_blank_roms_that_are_not_tables(tmp_path, value, match):
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, f"blank_roms = {value}\n" + BASE))


def test_rejects_duplicate_actions(tmp_path):
    text = BASE + '\n[[actions]]\nname = "up"\ninputs = ["up"]\n'
    with pytest.raises(GameDefError, match="duplicate action"):
        load_game(_write(tmp_path, text))


def test_rejects_missing_game_table(tmp_path):
    with pytest.raises(GameDefError, match=r"\[game\]"):
        load_game(_write(tmp_path, "schema_version = 1\n"))


READY = '\n[[ready]]\nfield = "score"\nop = ">="\nvalue = 5\n'


def test_a_game_is_ready_when_every_condition_holds(tmp_path):
    second = '\n[[ready]]\nfield = "counter"\nop = "=="\nvalue = 0\n'
    game = load_game(_write(tmp_path, BASE + READY + second))
    assert game.is_ready({"score": 5, "counter": 0})
    assert not game.is_ready({"score": 5, "counter": 1})
    assert not game.is_ready({"score": 4, "counter": 0})
    assert load_game(FIXTURE).ready == ()


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        ('"score"', '"nothing"', r"ready\[0\].field"),
        ('">="', '"=>"', r"ready\[0\].op"),
        ("5", "true", r"ready\[0\].value"),
        ("5", "5\nextra = 1", r"ready\[0\] has unknown keys"),
    ],
)
def test_rejects_invalid_ready_conditions(tmp_path, old, new, match):
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, BASE + READY.replace(old, new)))
