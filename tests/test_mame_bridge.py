import os

import numpy as np
import pytest

from killscreen.mame import MameBridge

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


def test_reset_is_deterministic(bridge):
    bridge.reset()
    _, a, _ = bridge.step("noop", 60)
    bridge.reset()
    _, b, _ = bridge.step("noop", 60)
    assert np.array_equal(a, b)


def test_coin_and_start_begin_game(bridge):
    bridge.reset()
    bridge.step("noop", 360)
    _, attract, _ = bridge.step("noop", 10)
    bridge.step("coin", 10)
    bridge.step("noop", 20)
    bridge.step("start", 10)
    _, playing, _ = bridge.step("noop", 240)
    assert not np.array_equal(attract, playing)
