"""Bridge startup and shutdown on real MAME, using machines that need no ROMs."""

import os
import shutil
import subprocess
import tempfile

import pytest

from killscreen.game import BlankRom
from killscreen.mame import MameBridge, MameBridgeError

pytestmark = pytest.mark.skipif(shutil.which("mame") is None, reason="mame not installed")


def test_failed_start_reports_mame_error_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    roms = tmp_path / "roms"
    roms.mkdir()
    fds = len(os.listdir("/dev/fd"))
    bridge = MameBridge("pacman", rom_path=str(roms))
    for _ in range(2):  # a failed start can be retried
        with pytest.raises(MameBridgeError, match=r"(?s)MAME exited with code.*NOT FOUND"):
            bridge.start()
    assert len(os.listdir("/dev/fd")) == fds
    assert list(tmp_path.iterdir()) == [roms]


def test_blank_roms_go_after_the_rom_path_in_the_session_folder(tmp_path, monkeypatch):
    launches = []
    popen = subprocess.Popen

    def record(args, **kwargs):
        launches.append((args, kwargs["env"]))
        return popen(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", record)
    monkeypatch.delenv("OSDPROCESSORS", raising=False)
    roms = tmp_path / "roms"
    roms.mkdir()
    with MameBridge("apexc", rom_path=str(roms), inputs={}) as bridge:
        assert not (bridge._tmp / "blank_roms").exists()
    monkeypatch.setenv("OSDPROCESSORS", "3")
    blank = BlankRom("chip", "a.bin", 16)
    with MameBridge("apexc", rom_path=str(roms), inputs={}, blank_roms=[blank]) as bridge:
        folder = bridge._tmp / "blank_roms"
        assert (folder / "chip" / "a.bin").read_bytes() == bytes(16)
    assert not folder.exists()
    assert list(roms.iterdir()) == []
    paths = [args[args.index("-rompath") + 1] for args, _ in launches]
    assert paths == [str(roms), f"{roms};{folder}"]
    assert [env["OSDPROCESSORS"] for _, env in launches] == ["1", "3"]


def test_mame_exits_when_the_python_side_goes_away(tmp_path):
    # apexc is a MAME machine with no ROMs.
    with MameBridge("apexc", rom_path=str(tmp_path), inputs={}) as bridge:
        bridge.step("noop", 5)
        os.close(bridge._req_fd)
        bridge._req_fd = None
        assert bridge._proc.wait(timeout=10) == 0


def test_a_bridge_that_does_not_draw_refuses_to_read_a_picture(tmp_path):
    for draw, skipped in ((True, "0"), (False, "10")):
        with MameBridge("apexc", rom_path=str(tmp_path), inputs={}, draw=draw) as bridge:
            args = bridge._proc.args
            assert args[args.index("-frameskip") + 1] == skipped
            if draw:
                assert bridge.step("noop", 1)[1] is not None
                continue
            with pytest.raises(MameBridgeError, match="draw=False"):
                bridge.step("noop", 1)
            assert bridge.step("noop", 1, pixels=False)[1] is None
