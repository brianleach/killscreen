import os

import numpy as np
import pytest

from killscreen.mame import MameBridge, MameBridgeError

pytestmark = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"),
    reason="KILLSCREEN_ROM_PATH not set",
)


@pytest.fixture(scope="module")
def bridge():
    with MameBridge("pacman") as b:
        yield b


def test_ping_and_screen_info(bridge):
    bridge.ping()
    info = bridge.info()
    assert (info.width, info.height) == (288, 224)
    assert info.rotation == 90


def test_step_returns_advancing_frames(bridge):
    bridge.reset()
    _, first, _ = bridge.step("noop", 30)
    _, second, _ = bridge.step("noop", 30)
    assert first.shape == (224, 288)
    assert first.dtype == np.uint32
    assert not np.array_equal(first, second)
    assert int((first & 0xFFFFFF).astype(bool).sum()) > 0


def test_ram_reads_widths_and_consistency(bridge):
    bridge.reset()
    (lo, hi, word) = bridge.read([(0x0000, 1), (0x0001, 1), (0x0000, 2)])
    assert word == lo | (hi << 8)


def test_write_sets_ram_without_advancing(bridge):
    ram = [(0x4C00 + i, 1) for i in range(0x3C0)]
    bridge.reset()
    # Into the attract mode, where every frame changes some of this RAM.
    bridge.step("noop", 600)
    before = bridge.read(ram)
    # Unused work RAM on Pac-Man's board; both bytes change.
    new = {0x4C00 + i: before[i] ^ 0xFF for i in (0x3A0, 0x3A1)}
    bridge.write(new)
    after = bridge.read(ram)
    assert {0x4C00 + i: v for i, v in enumerate(after) if v != before[i]} == new


@pytest.mark.parametrize("values", [{-0x4FA0: 5}, {0x4FA0: 0x100}, {0x4FA0: 1, 0x4FA1: -1}])
def test_write_refuses_what_is_not_an_address_and_a_byte(bridge, values):
    ram = [(0x4FA0, 1), (0x4FA1, 1)]
    bridge.write({0x4FA0: 0x55, 0x4FA1: 0x55})
    with pytest.raises(MameBridgeError, match="bad WRITE"):
        bridge.write(values)
    assert bridge.read(ram) == [0x55, 0x55]


def test_write_reports_a_reply_that_is_not_ok(bridge, monkeypatch):
    monkeypatch.setattr(bridge, "_send", lambda line: None)
    monkeypatch.setattr(bridge, "_read_line", lambda: "ERR")
    with pytest.raises(MameBridgeError, match="WRITE failed"):
        bridge.write({0x4C00: 0})


def test_reset_is_deterministic(bridge):
    bridge.reset()
    _, a, _ = bridge.step("noop", 60)
    bridge.reset()
    _, b, _ = bridge.step("noop", 60)
    assert np.array_equal(a, b)


def test_load_state_returns_to_the_saved_moment(bridge):
    ram = [(0x4C00 + i, 1) for i in range(0, 1024, 7)]
    bridge.reset()
    bridge.step("noop", 400)
    bridge.save_state("a")
    bridge.step("noop", 1)
    saved, _, _ = bridge.step("noop", 1, reads=ram)

    def replay():
        bridge.load_state("a")
        first, _, _ = bridge.step("noop", 1, reads=ram)
        later, pixels, _ = bridge.step("noop", 60, reads=ram)
        return first, later, pixels

    bridge.step("noop", 500)
    one = replay()
    bridge.step("noop", 123)
    two = replay()
    assert one[:2] == two[:2]
    assert np.array_equal(one[2], two[2])
    # The load itself runs one frame, so the first step lands two frames after the save.
    assert one[0] == saved


def test_a_save_still_waiting_is_taken_before_a_reset_load_or_save(bridge):
    ram = [(0x4C00 + i, 1) for i in range(0, 1024, 7)]

    def run_to_save(name):
        bridge.reset()
        bridge.step("noop", 400)
        bridge.save_state(name)

    run_to_save("stepped")
    bridge.step("noop", 1)
    saved, _, _ = bridge.step("noop", 1, reads=ram)

    run_to_save("reset")
    bridge.reset()
    bridge.step("noop", 30)
    bridge.save_state("loaded")
    bridge.load_state("reset")
    assert bridge.step("noop", 1, reads=ram)[0] == saved

    bridge.save_state("saved")
    bridge.save_state("last")
    for name in ("loaded", "saved", "last"):
        bridge.load_state(name)


def test_loading_a_missing_state_is_an_error(bridge):
    with pytest.raises(MameBridgeError, match="LOAD nope failed"):
        bridge.load_state("nope")
    bridge.ping()


def test_held_inputs_names_what_is_pressed(bridge):
    bridge.reset()
    bridge.step("noop", 2)
    assert bridge.held_inputs() == []
    bridge.step("up", 1)
    assert bridge.held_inputs() == ["up"]
    bridge.step("coin+left", 1)
    assert bridge.held_inputs() == ["coin", "left"]
    bridge.step("start", 1)
    assert bridge.held_inputs() == ["start"]
    bridge.step("noop", 1)
    assert bridge.held_inputs() == []


def test_coin_and_start_begin_game(bridge):
    bridge.reset()
    bridge.step("noop", 360)
    _, attract, _ = bridge.step("noop", 10)
    bridge.step("coin", 10)
    bridge.step("noop", 20)
    bridge.step("start", 10)
    _, playing, _ = bridge.step("noop", 240)
    assert not np.array_equal(attract, playing)
