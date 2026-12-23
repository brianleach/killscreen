from pathlib import Path

import pytest

from killscreen.env import _field_max
from killscreen.game import (
    BlankRom,
    FieldSpec,
    GameDefError,
    SumSpec,
    TotalByField,
    load_game,
)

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


def test_add_wraps_at_the_field_size():
    field = FieldSpec(0, 1, add=1)
    assert [field.decode([raw]) for raw in (2, 1, 0, 0xFF)] == [3, 2, 1, 0]
    assert FieldSpec(0, 2, add=1).decode([0xFF, 0x00]) == 0x100


def test_complement_can_depend_on_another_field(tmp_path):
    path = tmp_path / "game.toml"
    path.write_text(
        FIXTURE.read_text().replace(
            "[ram]",
            "[ram]\nboard = { address = 1 }\nleft = { address = 2, "
            'complement = { field = "board", values = [9, 10, 20], repeat = 2 } }',
            1,
        )
    )
    game = load_game(path)
    assert game.state_keys()[:2] == ["board", "left"]

    def left(board):
        return game.decode_state([board, 3] + [0] * (len(game.read_specs()[0]) - 2))["left"]

    # 9 and 10, then 20 and 10 by turns.
    assert [left(board) for board in range(6)] == [6, 7, 17, 7, 17, 7]


@pytest.mark.parametrize(
    ("complement", "match"),
    [
        ('{ field = "nothing", values = [1], repeat = 1 }', "must be a plain RAM field"),
        ('{ field = "left", values = [1], repeat = 1 }', "must be a plain RAM field"),
        ('{ field = "score", values = [], repeat = 1 }', "values must be"),
        ('{ field = "score", values = [1], repeat = 2 }', "repeat must be"),
        ('{ field = "score", values = [1], repeat = 0 }', "repeat must be"),
        ("{ field = 3, values = [1], repeat = 1 }", "field must be a string"),
        ('{ field = "score", values = [1] }', "must have field, values and repeat"),
    ],
)
def test_rejects_invalid_complement_tables(tmp_path, complement, match):
    path = tmp_path / "game.toml"
    path.write_text(
        FIXTURE.read_text().replace(
            "[ram]", f"[ram]\nleft = {{ address = 2, complement = {complement} }}", 1
        )
    )
    with pytest.raises(GameDefError, match=match):
        load_game(path)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("lives = { address = 0x110 }", "lives = { sum = [{ address = 1, TABLE }] }"),
        ("x = { address = 0x200 }", "x = { address = 0x200, TABLE }"),
        (
            "[reward]",
            "[[ram_records]]\nname = 'r'\nbase = 1\ncount = 1\nstride = 1\n"
            "fields = { x = { offset = 0, TABLE } }\n\n[reward]",
        ),
    ],
)
def test_complement_tables_belong_to_plain_ram_fields(tmp_path, old, new):
    table = 'complement = { field = "score", values = [1], repeat = 1 }'
    text = BASE.replace(old, new.replace("TABLE", table))
    with pytest.raises(GameDefError, match="complement must be a non-negative integer"):
        load_game(_write(tmp_path, text))


def test_complement_tables_cannot_look_up_a_sum(tmp_path):
    text = BASE.replace(
        "[ram]",
        "[ram]\ntotal = { sum = [{ address = 1 }] }\nleft = { address = 2, "
        'complement = { field = "total", values = [1], repeat = 1 } }',
        1,
    )
    with pytest.raises(GameDefError, match="must be a plain RAM field"):
        load_game(_write(tmp_path, text))


@pytest.mark.parametrize(
    ("field", "most"),
    [
        (FieldSpec(0, 2), 0xFFFF),
        (FieldSpec(0, 2, encoding="bcd"), 9999),
        (FieldSpec(0, mask=0x0C), 3),
        (FieldSpec(0, complement=300), 300),
        (FieldSpec(0, add=1), 255),
        (FieldSpec(0, complement=TotalByField("level", (240, 300), 1)), 300),
        (SumSpec(((FieldSpec(0, 2, encoding="bcd"), 10),)), 99990),
        (SumSpec(((FieldSpec(0), 1), (FieldSpec(1, mask=1, complement=1), 1))), 256),
    ],
)
def test_field_max_covers_every_kind_of_field(field, most):
    assert _field_max(field) == most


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
        ("value = 0", 'value = "zero"', "value must be"),
        ('encoding = "bcd"', 'encoding = "bcd", mask = 1', "mask does not work with bcd"),
        ("address = 0x110 }", "address = 0x110, mask = 0 }", "mask must be a positive"),
        ("address = 0x110 }", "address = 0x110, mask = 256 }", "mask must be a positive"),
        ("address = 0x110 }", 'address = 0x110, mask = "1" }', "mask must be a positive"),
        ('encoding = "bcd"', 'encoding = "bcd", add = 1', "add does not work with bcd or mask"),
        ("address = 0x110 }", "address = 0x110, add = 1, mask = 1 }", "add does not work with"),
        ("address = 0x110 }", "address = 0x110, add = 256 }", "add must be a non-negative"),
        ("address = 0x110 }", "address = 0x110, add = -1 }", "add must be a non-negative"),
        ("address = 0x110 }", "address = 0x110, feature = 0 }", "feature must be true or false"),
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


def test_sum_field_adds_weighted_parts(tmp_path):
    low = FieldSpec(0xA8, encoding="bcd")
    field = SumSpec(((low, 1), (FieldSpec(0xAA, encoding="bcd"), 100)))
    assert field.read_specs() == [(0xA8, 1), (0xAA, 1)]
    assert field.decode([0x34, 0x12]) == 1234

    text = BASE.replace(
        "lives = { address = 0x110 }",
        "lives = { sum = [{ address = 0x110, weight = 10 }, { address = 0x120, size = 2 }] }",
    )
    game = load_game(_write(tmp_path, text))
    reads, offsets = game.read_specs()
    start = dict(offsets)["lives"]
    assert reads[start : start + 3] == [(0x110, 1), (0x120, 1), (0x121, 1)]
    values = [0] * len(reads)
    values[start : start + 3] = [2, 1, 1]
    values[dict(offsets)["level"]] = 7
    state = game.decode_state(values)
    assert (state["lives"], state["level"]) == (2 * 10 + 257, 7)


@pytest.mark.parametrize(
    ("lives", "match"),
    [
        ("{ sum = [] }", "sum must be a non-empty array"),
        ("{ sum = [{ address = 1 }], size = 2 }", "no other keys next to sum"),
        ("{ sum = [{ address = 1, weight = 0 }] }", "weight must be a positive integer"),
        ("{ sum = [{ weight = 2 }] }", "address must be"),
    ],
)
def test_rejects_invalid_sums(tmp_path, lives, match):
    text = BASE.replace("lives = { address = 0x110 }", f"lives = {lives}")
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, text))


AXES = '\n[axes]\nroll = [":TRACK", "Trackball X"]\n'


def test_loads_axes(tmp_path):
    assert load_game(FIXTURE).axes == {}
    text = BASE + AXES + '\n[[actions]]\nname = "roll_up"\ninputs = ["up"]\naxes = { roll = -3 }\n'
    game = load_game(_write(tmp_path, text))
    assert game.axes == {"roll": (":TRACK", "Trackball X")}
    assert game.action_input_string("roll_up") == "up+roll:-3"


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ('[axes]\nroll = [":TRACK"]', "must be .port, field."),
        ('[axes]\nup = [":TRACK", "Trackball X"]', "in both"),
        (AXES + '[[actions]]\nname = "a"\naxes = { spin = 1 }', "unknown axis 'spin'"),
        (AXES + '[[actions]]\nname = "a"\naxes = { roll = 0 }', "nonzero integer"),
        (AXES + '[[actions]]\nname = "a"\naxes = [1]', "axes must be a table"),
    ],
)
def test_rejects_invalid_axes(tmp_path, section, match):
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, BASE + "\n" + section + "\n"))


def test_start_delay_place(tmp_path):
    assert load_game(FIXTURE).start.delay_before_start is False
    text = BASE.replace("ready_frames = 5", "ready_frames = 5\ndelay_before_start = true")
    assert load_game(_write(tmp_path, text)).start.delay_before_start is True
    with pytest.raises(GameDefError, match="true or false"):
        load_game(_write(tmp_path, text.replace("= true", "= 1")))


def test_loads_counters(tmp_path):
    assert load_game(FIXTURE).counters == {}
    text = BASE + '\n[counters]\nwaves = { field = "lives", op = "==", value = 3 }\n'
    counter = load_game(_write(tmp_path, text)).counters["waves"]
    assert (counter.is_done({"lives": 3}), counter.is_done({"lives": 2})) == (True, False)


@pytest.mark.parametrize(
    ("counter", "match"),
    [
        ('waves = { field = "nope", op = "==", value = 3 }', "not a RAM field"),
        ('waves = { field = "lives", op = "==" }', "value must be an integer"),
        ('level = { field = "lives", op = "==", value = 3 }', "repeats RAM fields"),
    ],
)
def test_rejects_invalid_counters(tmp_path, counter, match):
    with pytest.raises(GameDefError, match=match):
        load_game(_write(tmp_path, BASE + "\n[counters]\n" + counter + "\n"))


def test_loads_broken_conditions(tmp_path):
    assert load_game(FIXTURE).broken == ()
    text = BASE + '\n[[broken]]\nfield = "lives"\nop = ">"\nvalue = 5\n'
    (condition,) = load_game(_write(tmp_path, text)).broken
    assert (condition.is_done({"lives": 6}), condition.is_done({"lives": 5})) == (True, False)
    with pytest.raises(GameDefError, match="broken.. must be an array"):
        load_game(_write(tmp_path, BASE + "\n[broken]\nfield = 1\n"))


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


def test_a_level_can_have_several_rounds(tmp_path):
    assert load_game(FIXTURE).rounds_per_level == 1
    more = BASE.replace("[game]\n", "[game]\nrounds_per_level = 4\n")
    assert load_game(_write(tmp_path, more)).rounds_per_level == 4
    for bad in ("0", "true", '"4"'):
        with pytest.raises(GameDefError, match="rounds_per_level"):
            load_game(_write(tmp_path, more.replace("= 4", f"= {bad}")))
