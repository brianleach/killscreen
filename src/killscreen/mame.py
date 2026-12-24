"""Lockstep client for stock MAME via the killscreen_bridge.lua script.

Transport: two named pipes (FIFOs). Stock MAME's Lua has no sockets; a FIFO pair
is the simplest reliable channel. The Lua script blocks on the request FIFO
between commands, so emulation does not advance until Python asks for frames.
"""

from __future__ import annotations

import os
import select
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from killscreen.game import BlankRom

BRIDGE_LUA = Path(__file__).resolve().parents[2] / "mame" / "killscreen_bridge.lua"

# Pac-Man default input tokens. Milestone 2 moves this into the game definition.
PACMAN_INPUTS: dict[str, tuple[str, str]] = {
    "up": (":IN0", "P1 Up"),
    "down": (":IN0", "P1 Down"),
    "left": (":IN0", "P1 Left"),
    "right": (":IN0", "P1 Right"),
    "coin": (":IN0", "Coin 1"),
    "start": (":IN1", "1 Player Start"),
}


@dataclass(frozen=True)
class ScreenInfo:
    width: int
    height: int
    rotation: int
    flipx: bool
    flipy: bool


class MameBridgeError(RuntimeError):
    pass


class MameExited(MameBridgeError):
    pass


class MameBridge:
    """One MAME process in lockstep with Python.

    With `record` MAME writes the inputs to that file from power-on, for its own -playback. The
    file holds one game: playback makes no soft reset, loads no state and writes no memory.

    With draw=False MAME draws only 2 pictures in 12, which saves time and changes nothing in
    the game's memory. There is then no picture to read.
    """

    def __init__(
        self,
        romset: str,
        *,
        rom_path: str | None = None,
        draw: bool = True,
        inputs: dict[str, tuple[str, str]] | None = None,
        axes: dict[str, tuple[str, str]] | None = None,
        blank_roms: Sequence[BlankRom] = (),
        boot_delay: float = 1.0,
        reset_frames: int = 60,
        mame_bin: str = "mame",
        timeout: float = 60.0,
        mame_args: Sequence[str] = (),
        record: Path | None = None,
    ) -> None:
        if record is not None and axes:
            raise ValueError(f"cannot record {romset}: the file would not hold its trackball moves")
        self.romset = romset
        self.rom_path = rom_path or os.environ.get("KILLSCREEN_ROM_PATH")
        if not self.rom_path:
            raise MameBridgeError(
                "KILLSCREEN_ROM_PATH is not set. Point it at your MAME ROM directory."
            )
        self.draw = draw
        self.inputs = PACMAN_INPUTS if inputs is None else inputs
        self.axes = axes or {}
        self.blank_roms = tuple(blank_roms)
        self.boot_delay = boot_delay
        self.reset_frames = reset_frames
        self.mame_bin = mame_bin
        self.timeout = timeout
        self.mame_args = list(mame_args)
        self.record = record
        if record is not None:
            folder = record.resolve().parent
            self.mame_args += ["-input_directory", str(folder), "-record", record.name]
        self._stepped = False

        self._tmp: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._req_fd: int | None = None
        self._resp_fd: int | None = None
        self._buf = bytearray()
        self._stderr_path: Path | None = None
        self._save_pending = False

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> MameBridge:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None:
            raise MameBridgeError("bridge already started")
        try:
            self._launch()
        except BaseException:
            self._kill()
            self.close()
            raise

    def _launch(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix="killscreen-"))
        req_fifo = self._tmp / "req.fifo"
        resp_fifo = self._tmp / "resp.fifo"
        os.mkfifo(req_fifo)
        os.mkfifo(resp_fifo)
        config_path = self._tmp / "config.lua"
        config_path.write_text(self._config_lua(req_fifo, resp_fifo))
        # Per-session MAME dirs: parallel instances must not share nvram/cfg,
        # and nothing persists between sessions.
        dirs = {}
        for name in ("nvram", "cfg", "state", "snapshot"):
            d = self._tmp / name
            d.mkdir()
            dirs[name] = d

        env = os.environ.copy()
        env["KILLSCREEN_BRIDGE_CONFIG"] = str(config_path)
        env["SDL_VIDEODRIVER"] = "dummy"
        env["SDL_AUDIODRIVER"] = "dummy"
        # For some games MAME starts worker threads that nearly double its CPU use and
        # make it no faster (Donkey Kong; Pac-Man and Q*bert get none).
        env.setdefault("OSDPROCESSORS", "1")
        self._stderr_path = self._tmp / "mame.log"
        stderr = open(self._stderr_path, "wb")
        try:
            self._proc = subprocess.Popen(
                [
                    self.mame_bin,
                    self.romset,
                    "-rompath",
                    self._rom_path_with_blanks(),
                    "-nvram_directory",
                    str(dirs["nvram"]),
                    "-cfg_directory",
                    str(dirs["cfg"]),
                    "-state_directory",
                    str(dirs["state"]),
                    "-snapshot_directory",
                    str(dirs["snapshot"]),
                    "-video",
                    "none",
                    "-sound",
                    "none",
                    # MAME mixes the sound even with none played: a low rate saves the time.
                    "-samplerate",
                    "1000",
                    "-nothrottle",
                    "-skip_gameinfo",
                    "-frameskip",
                    "0" if self.draw else "10",
                    "-noplugins",
                    "-autoboot_script",
                    str(BRIDGE_LUA),
                    "-autoboot_delay",
                    str(self.boot_delay),
                    *self.mame_args,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                env=env,
            )
        finally:
            stderr.close()

        # O_RDWR on a FIFO never blocks and keeps both ends alive, so reads
        # never see EOF when MAME dies; _fill polls the process instead.
        self._req_fd = os.open(req_fifo, os.O_RDWR)
        self._resp_fd = os.open(resp_fifo, os.O_RDWR)
        header = self._read_line()
        if not header.startswith("READY"):
            raise MameBridgeError(f"unexpected bridge greeting: {header!r}")

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._send("QUIT")
                self._read_line()
            except Exception:
                pass
            try:
                # A killed MAME leaves only the header of a recording.
                self._proc.wait(timeout=5 if self.record is None else self.timeout)
            except subprocess.TimeoutExpired:
                self._kill()
        self._proc = None
        self._buf.clear()
        for attr in ("_req_fd", "_resp_fd"):
            fd = getattr(self, attr)
            if fd is not None:
                os.close(fd)
                setattr(self, attr, None)
        if self._tmp is not None:
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None

    def _kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait(timeout=5)

    def _rom_path_with_blanks(self) -> str:
        """The user's ROM path, then a session folder with zero-filled stand-ins, if any."""
        if not self.blank_roms:
            return self.rom_path
        assert self._tmp is not None
        blanks = self._tmp / "blank_roms"
        for rom in self.blank_roms:
            folder = blanks / rom.set
            folder.mkdir(parents=True, exist_ok=True)
            (folder / rom.file).write_bytes(bytes(rom.size))
        # Last, so a real file in the user's folder is used instead.
        return f"{self.rom_path};{blanks}"

    # -- transport ---------------------------------------------------------

    def _config_lua(self, req_fifo: Path, resp_fifo: Path) -> str:
        inputs_lua, axes_lua = (
            "\n".join(
                f'  ["{token}"] = {{ port = "{port}", field = "{field}" }},'
                for token, (port, field) in table.items()
            )
            for table in (self.inputs, self.axes)
        )
        return (
            "return {\n"
            f'  req_fifo = "{req_fifo}",\n'
            f'  resp_fifo = "{resp_fifo}",\n'
            f"  reset_frames = {self.reset_frames},\n"
            "  inputs = {\n"
            f"{inputs_lua}\n"
            "  },\n"
            "  axes = {\n"
            f"{axes_lua}\n"
            "  },\n"
            "}\n"
        )

    def _send(self, line: str) -> None:
        assert self._req_fd is not None
        os.write(self._req_fd, (line + "\n").encode())

    def _fill(self, deadline: float) -> None:
        assert self._resp_fd is not None and self._proc is not None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MameBridgeError(f"timed out waiting for bridge reply{self._log_tail()}")
        # Poll before select: a process that has already exited can write nothing
        # more, so an empty pipe then means no reply is coming.
        exit_code = self._proc.poll()
        ready, _, _ = select.select([self._resp_fd], [], [], min(remaining, 0.25))
        if not ready:
            if exit_code is not None:
                raise MameExited(f"MAME exited with code {exit_code}{self._log_tail()}")
            return
        chunk = os.read(self._resp_fd, 65536)
        if not chunk:
            raise MameBridgeError("bridge closed the response pipe")
        self._buf.extend(chunk)

    def _read_line(self) -> str:
        deadline = time.monotonic() + self.timeout
        while True:
            idx = self._buf.find(b"\n")
            if idx >= 0:
                line = bytes(self._buf[:idx]).decode()
                del self._buf[: idx + 1]
                return line
            self._fill(deadline)

    def _read_exact(self, n: int) -> bytes:
        deadline = time.monotonic() + self.timeout
        while len(self._buf) < n:
            self._fill(deadline)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _log_tail(self) -> str:
        if self._stderr_path is None or not self._stderr_path.exists():
            return ""
        text = self._stderr_path.read_text(errors="replace").strip()
        return f"\n--- mame stderr ---\n{text[-2000:]}" if text else ""

    # -- commands ----------------------------------------------------------

    def ping(self) -> None:
        self._send("PING")
        reply = self._read_line()
        if reply != "PONG":
            raise MameBridgeError(f"unexpected PING reply: {reply!r}")

    def info(self) -> ScreenInfo:
        self._send("INFO")
        parts = self._read_line().split()
        if parts[0] != "OK":
            raise MameBridgeError(f"INFO failed: {parts}")
        return ScreenInfo(
            width=int(parts[1]),
            height=int(parts[2]),
            rotation=int(parts[3]),
            flipx=parts[4] == "true",
            flipy=parts[5] == "true",
        )

    def _spec(self, reads: Sequence[tuple[int, int]] | None) -> str:
        if not reads:
            return ""
        return ",".join(f"{addr:x}:{size}" for addr, size in reads)

    def read(self, reads: Sequence[tuple[int, int]]) -> list[int]:
        self._send("READ " + self._spec(reads))
        parts = self._read_line().split()
        if parts[0] != "OK":
            raise MameBridgeError(f"READ failed: {parts}")
        if len(parts) == 1:
            return []
        return [int(v) for v in parts[1].split(",")]

    def write(self, values: dict[int, int]) -> None:
        """Set bytes of the main CPU's memory, by address, without advancing a frame.

        A save still waiting for its step is taken after the write, so it holds these bytes."""
        self._refuse_while_recording("written memory")
        self._send("WRITE " + ",".join(f"{addr:x}:{value:x}" for addr, value in values.items()))
        reply = self._read_line()
        if reply != "OK":
            raise MameBridgeError(f"WRITE failed: {reply!r}")

    def held_inputs(self) -> list[str]:
        """Input tokens pressed right now, whoever is pressing them."""
        self._send("HELD")
        parts = self._read_line().split()
        if parts[0] != "OK":
            raise MameBridgeError(f"HELD failed: {parts}")
        return sorted(parts[1:])

    def step(
        self,
        action: str,
        frames: int,
        reads: Sequence[tuple[int, int]] | None = None,
        *,
        range_read: tuple[int, int] | None = None,
        pixels: bool = True,
    ) -> tuple[list[int], np.ndarray | None, bytes | None]:
        """Apply action, advance `frames` frames.

        An action is input tokens and axis turns joined by "+", such as "fire+roll_x:-4",
        which holds fire and turns roll_x by -4 counts before each frame.

        Returns (ram values, pixels, range bytes). Pixels are a (height, width)
        uint32 array in MAME's RGB-packed format (0xAARRGGBB), native
        orientation, or None when pixels=False. Range bytes come from a
        contiguous read of (address, length) main-CPU bytes, or None.
        """
        if pixels and not self.draw:
            raise MameBridgeError("no pixels to read: this MAME was started with draw=False")
        spec = self._spec(reads) or "-"
        range_spec = f"{range_read[0]:x}:{range_read[1]:x}" if range_read else "-"
        self._send(f"STEP {action} {frames} {spec} {range_spec} {1 if pixels else 0}")
        parts = self._read_line().split()
        self._save_pending = False
        self._stepped = True
        if parts[0] != "OK":
            raise MameBridgeError(f"STEP failed: {parts}")
        values = [int(v) for v in parts[1].split(",")] if parts[1] != "-" else []
        width, height = int(parts[2]), int(parts[3])
        range_bytes = bytes.fromhex(parts[4]) if parts[4] != "-" else None
        frame = None
        if pixels:
            payload = self._read_exact(width * height * 4)
            frame = np.frombuffer(payload, dtype=np.uint32).reshape(height, width)
        return values, frame, range_bytes

    def _state_path(self, name: str) -> Path:
        assert self._tmp is not None
        return self._tmp / "state" / f"{name}.sta"

    def _take_pending_save(self) -> None:
        # MAME drops a waiting save when another save or a load is scheduled, and
        # a save taken during a reset loads back as a machine that resets again.
        if self._save_pending:
            self.step("noop", 1, pixels=False)

    def save_state(self, name: str) -> None:
        """Save the machine at the start of the next step, under the session temp dir."""
        self._take_pending_save()
        self._send(f"SAVE {self._state_path(name)}")
        reply = self._read_line()
        if reply != "OK":
            raise MameBridgeError(f"SAVE failed: {reply!r}")
        self._save_pending = True

    def _refuse_while_recording(self, what: str) -> None:
        if self.record is not None:
            raise MameBridgeError(f"{self.record} records inputs only: {what} would not replay")

    def load_state(self, name: str) -> None:
        self._refuse_while_recording("a loaded state")
        self._take_pending_save()
        self._send(f"LOAD {self._state_path(name)}")
        reply = self._read_line()
        if reply != "OK":
            raise MameBridgeError(f"LOAD {name} failed: {reply!r}")

    def _state_files(self, name: str, path: Path) -> list[tuple[Path, Path]]:
        """A state's files in the session, each with its place outside it.

        With axes there is a second one, where the bridge script writes their positions."""
        return [
            (Path(f"{self._state_path(name)}{end}"), Path(f"{path.resolve()}{end}"))
            for end in (("", ".axes") if self.axes else ("",))
        ]

    def add_state(self, name: str, path: Path) -> None:
        """Make a state file from elsewhere loadable as `name`."""
        for inside, outside in self._state_files(name, path):
            inside.symlink_to(outside)

    def keep_state(self, name: str, path: Path) -> None:
        """Copy a saved state out of the session, which deletes its own on close."""
        self._take_pending_save()
        for inside, outside in self._state_files(name, path):
            shutil.copyfile(inside, outside)

    def reset(self) -> None:
        if self.record is not None:
            if self._stepped:
                raise MameBridgeError(
                    f"{self.record} holds one game: record the next with a new MAME process"
                )
            return  # fresh from power-on, and playback would not make the soft reset
        # soft_reset restarts the autoboot script, which replies READY.
        self._take_pending_save()
        self._send("RESET")
        while True:
            line = self._read_line()
            if line.startswith("READY"):
                return
            if line.startswith("ERR"):
                raise MameBridgeError(f"RESET failed: {line!r}")
