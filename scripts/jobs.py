"""Take turns with heavy jobs, and show what runs.

    python scripts/jobs.py run --name NAME [--light] [--total N] -- COMMAND...
    python scripts/jobs.py list [--watch]

One heavy and one light job run at a time, in the order they were started. All worktrees
share the list in data/jobs of the main checkout. Linux only, as it reads /proc.

A job has three files there: N.lock, N.json and N.log. jobs.py holds a lock on N.lock from
joining the list until it exits, and the kernel lets go of it however jobs.py ends. A job
with a free lock and no end written in N.json lost its jobs.py. Its command may still be
running, so the next job of that kind stops what is left of it before it starts. The
processes of a job are known by a mark in their environment, as a pid may be reused.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

MARK = "KILLSCREEN_JOB"
FOLDER = "KILLSCREEN_JOBS_DIR"
GRACE = 10.0  # seconds between asking a process to stop and killing it, and again to give up
POLL = 0.2
SHOWN = 5  # finished jobs in the list
TAIL = 1 << 20  # bytes at the end of a log that the list reads

# What train_ppo.py (its gate lines too) and pretrain.py print.
STEP = re.compile(r'(?:\[gate )?(step) +(\d+)|\{?"?(update)"?:? (\d+)')
# plan_games.py prints one such line for each finished game.
GAME = '{"seed":'


def jobs_folder() -> Path:
    if os.environ.get(FOLDER):
        return Path(os.environ[FOLDER]).resolve()
    git = ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"]
    common = subprocess.check_output(git, cwd=Path(__file__).resolve().parent, text=True)
    return Path(common.strip()).parent / "data" / "jobs"


def load(folder: Path, number: int) -> dict | None:
    try:
        return json.loads((folder / f"{number}.json").read_text())
    except (FileNotFoundError, ValueError):  # ValueError: cut short, as after a power cut
        return None


def save(folder: Path, job: dict) -> None:
    new = folder / f"{job['number']}.json.{os.getpid()}"
    new.write_text(json.dumps(job, indent=1))
    new.replace(folder / f"{job['number']}.json")


def numbers(folder: Path) -> list[int]:
    return sorted(int(path.stem) for path in folder.glob("*.json"))


def held(folder: Path, number: int) -> bool:
    """Whether the job's jobs.py lives. Ask this before reading the job's file: the end is
    written before the lock is let go."""
    try:
        with open(folder / f"{number}.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def join(folder: Path, job: dict):
    """Put the job at the end of the list. Returns its lock and the jobs it waits for."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "list.lock", "w") as one_at_a_time:
        fcntl.flock(one_at_a_time, fcntl.LOCK_EX)
        there = numbers(folder)
        job["number"] = max(there, default=0) + 1
        # A job whose file cannot be read is waited for too, whatever its kind.
        ahead = [
            n
            for n in there
            if not (other := load(folder, n))
            or (other["kind"] == job["kind"] and "ended" not in other)
        ]
        lock = open(folder / f"{job['number']}.lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save(folder, job)
    return lock, ahead


def belongs(pid: int, token: str) -> bool:
    try:
        return f"{MARK}={token}".encode() in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except OSError:
        return False  # another user's, or gone


def processes(token: str) -> list[int]:
    return [int(p.name) for p in Path("/proc").glob("[0-9]*") if belongs(int(p.name), token)]


def send(pid: int, token: str, signum: int) -> None:
    # Look again right before: the search took a while and the pid may be another's by now.
    if belongs(pid, token):
        try:
            os.kill(pid, signum)
        except ProcessLookupError:
            pass


def stop(token: str) -> list[int]:
    """End every process of a job. Returns those that even SIGKILL did not end."""
    kill_at = time.monotonic() + GRACE
    asked = set()
    while pids := processes(token):
        now = time.monotonic()
        if now > kill_at + GRACE:
            return pids
        for pid in pids:
            if now > kill_at:
                send(pid, token, signal.SIGKILL)
            elif pid not in asked:
                send(pid, token, signal.SIGTERM)
                asked.add(pid)
        time.sleep(POLL / 2)
    return []


def write(stream, data: bytes) -> None:
    try:
        stream.buffer.write(data)
        stream.flush()
    except OSError:
        # The terminal is gone. The job and its log go on.
        os.dup2(os.open(os.devnull, os.O_WRONLY), stream.fileno())


def show(log) -> None:
    """Pass on what the reader takes right now. One that has stopped reading must not hold up
    the job, its end or a signal, and the log has everything."""
    try:
        # A pipe that can be written takes 4096 bytes without waiting. What the command writes
        # from now on is left for the next call, so that a flood cannot keep a signal waiting.
        size = os.fstat(log.fileno()).st_size
        while log.tell() < size and select.select([], [1], [], 0)[1]:
            data = log.read(min(4096, size - log.tell()))
            log.seek(os.write(1, data) - len(data), 1)
    except OSError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # the terminal is gone


def say(text: str) -> None:
    write(sys.stderr, f"jobs: {text}\n".encode())


def end(folder: Path, job: dict, code: int | None, note: str) -> None:
    job.update(ended=time.time(), exit=code, note=note)
    save(folder, job)


def clear(folder: Path, number: int) -> None:
    """Deal with a job ahead whose lock is free."""
    job = load(folder, number)
    if job is None or "ended" in job:
        return
    left = processes(job["token"])
    if left:
        say(f"stopping {len(left)} processes left by job {number} ({job['name']})")
    stuck = stop(job["token"])
    note = "its jobs.py was killed"
    if left:
        note += f", the next job stopped {len(left)} processes"
    if stuck:
        note += f", {len(stuck)} would not stop: {stuck}"
        say(f"job {number}: {note}")
    end(folder, job, None, note)


def run(args: argparse.Namespace, command: list[str], folder: Path) -> int:
    if MARK in os.environ:
        sys.exit("jobs: already inside a job, which would wait for itself. Run the command alone.")
    got: list[int] = []
    caught = [
        signum
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
        if signal.getsignal(signum) != signal.SIG_IGN  # as under nohup
    ]
    for signum in caught:
        signal.signal(signum, lambda number, _: got.append(number))

    job = {
        "name": args.name,
        "kind": "light" if args.light else "heavy",
        "total": args.total,
        "folder": os.getcwd(),
        "command": command,
        "token": uuid.uuid4().hex,
        "queued": time.time(),
    }
    lock, ahead = join(folder, job)
    with lock:
        if ahead:
            say(f"job {job['number']} waits for {len(ahead)} {job['kind']} job(s): {ahead}")
        while ahead and not got:
            if held(folder, ahead[0]):
                time.sleep(POLL)
            else:
                clear(folder, ahead.pop(0))
        if got:
            end(folder, job, 128 + got[0], "stopped while waiting")
            return 128 + got[0]
        code, note, seen = start(folder, job, command, got)
        end(folder, job, code, note)
    # The turn is over, so waiting for a slow reader now holds up nothing but this.
    for signum in caught:
        signal.signal(signum, signal.SIG_DFL)
    with open(folder / f"{job['number']}.log", "rb") as rest:
        rest.seek(seen)
        while data := rest.read(1 << 20):
            write(sys.stdout, data)
    return code


def start(folder: Path, job: dict, command: list[str], got: list[int]) -> tuple[int, str, int]:
    """Run the command. Returns its exit code, a note and how much of the log was shown."""
    log = folder / f"{job['number']}.log"
    say(f"job {job['number']} starts, log {log}")
    job["started"] = time.time()
    # Python holds back what it prints to a file, which would look like a job without output.
    env = {"PYTHONUNBUFFERED": "1", **os.environ, MARK: job["token"]}
    with open(log, "wb") as out:
        save(folder, job)
        try:
            child = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                env=env,
                start_new_session=True,
            )
        except OSError as error:
            say(str(error))
            return 127, str(error), 0
    with open(log, "rb") as shown:
        try:
            while True:
                code = child.poll()
                show(shown)
                if code is not None or got:
                    break
                time.sleep(POLL)
        finally:
            stopped = got[0] if got else None
            # Also after a normal end: nothing of this job may run beside the next one.
            stuck = stop(job["token"])
        show(shown)
        seen = shown.tell()
    note = f"{len(stuck)} processes would not stop: {stuck}" if stuck else ""
    if note:
        say(note)
    if code is None:
        return 128 + stopped, note or f"stopped by {signal.Signals(stopped).name}", seen
    return (code if code >= 0 else 128 - code), note, seen


def span(seconds: float) -> str:
    minutes = int(seconds // 60)
    if minutes < 1:
        return f"{max(0, int(seconds))} s"
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60} min"


def progress(text: str, total: int | None) -> str:
    """The last step in a log, or its last line when it has none. Games are counted, so the
    count is short when the list read only the end of a long log."""
    done = unit = None
    games = 0
    last = ""
    for line in text.splitlines():
        last = line if line.strip() else last
        if found := STEP.match(line):
            unit, done = (part for part in found.groups() if part)
        elif line.startswith(GAME):
            games += 1
            unit, done = "games", games
    if done is None:
        last = "".join(c for c in last if c.isprintable()).strip()
        return f"last line: {last[:80]}" if last else ""
    if not total:
        return f"{unit} {done}"
    return f"{unit} {done} of {total} ({100 * int(done) // total}%)"


def output(folder: Path, job: dict, now: float) -> list[str]:
    log = folder / f"{job['number']}.log"
    if not log.exists():
        return []
    stat = log.stat()
    quiet = now - stat.st_mtime
    recent = quiet < 60 and stat.st_size
    grew = f"output {span(quiet)} ago" if recent else f"no output for {span(quiet)}"
    with open(log, "rb") as end_of_log:
        end_of_log.seek(max(0, stat.st_size - TAIL))
        text = end_of_log.read().decode(errors="replace")
    return [grew, progress(text, job["total"])]


def flywheel(commands: dict[int, list[str]]) -> str:
    pids = [
        pid
        for pid, words in commands.items()
        if any(
            Path(a).name == "torch_worker.py" and b == "train"
            for a, b in zip(words, words[1:], strict=False)
        )
    ]
    if not pids:
        return ""
    return f"Flywheel is training (pid {', '.join(map(str, pids))}). Jobs here do not wait for it."


def commands() -> dict[int, list[str]]:
    found = {}
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            found[int(path.parent.name)] = path.read_text(errors="replace").split("\0")
        except OSError:
            pass
    return found


def listing(folder: Path) -> str:
    now = time.time()
    running, waiting, finished = [], [], []
    for number in numbers(folder):
        alive = held(folder, number)
        job = load(folder, number)
        if job is None:
            continue
        row = [str(number), job["kind"], job["name"]]
        where = job["folder"].replace(str(Path.home()), "~", 1)
        if "ended" in job:
            took = f"ran {span(job['ended'] - job['started'])}" if "started" in job else "never ran"
            code = "no exit code" if job["exit"] is None else f"exit {job['exit']}"
            ago = f"ended {span(now - job['ended'])} ago"
            finished.append((job["ended"], [*row, code, took, ago, where, job["note"]]))
        elif not alive and (left := len(processes(job["token"]))):
            note = f"ITS jobs.py WAS KILLED, {left} processes still run until the next "
            note += f"{job['kind']} job stops them"
            running.append([*row, *output(folder, job, now), where, note])
        elif not alive:
            finished.append((now, [*row, "no exit code", "its jobs.py was killed", "", where, ""]))
        elif "started" in job:
            ran = f"running {span(now - job['started'])}"
            running.append([*row, ran, *output(folder, job, now), where])
        else:
            waiting.append([*row, f"waiting {span(now - job['queued'])}", where])
    finished = [row for _, row in sorted(finished, key=lambda item: item[0])[-SHOWN:]]
    lines = [f"Jobs in {folder} (N.log is the output of job N)"]
    for title, rows in (("Running", running), ("Waiting", waiting), ("Finished", finished)):
        lines += [title, *(table(rows) or ["  none"])]
    return "\n".join(lines + [line for line in [flywheel(commands())] if line])


def table(rows: list[list[str]]) -> list[str]:
    widths = [0] * max(map(len, rows), default=0)
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    return [
        "  " + "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=False)).rstrip()
        for row in rows
    ]


def main() -> int:
    words = sys.argv[1:]
    command: list[str] = []
    if "--" in words:
        at = words.index("--")
        words, command = words[:at], words[at + 1 :]
    parser = argparse.ArgumentParser(
        description="Take turns with heavy jobs, and show what runs.",
        epilog="run needs -- and the command at the end: jobs.py run --name NAME -- COMMAND...",
    )
    actions = parser.add_subparsers(dest="action", required=True)
    runs = actions.add_parser("run", help="wait for a turn, then run the command after --")
    runs.add_argument("--name", required=True)
    runs.add_argument("--light", action="store_true", help="may run beside a heavy job")
    runs.add_argument("--total", type=int, help="steps, updates or games in all, for the percent")
    lists = actions.add_parser("list", help="show the jobs")
    lists.add_argument("--watch", action="store_true", help="show them again every 2 seconds")
    args = parser.parse_args(words)
    if (args.action == "run") != bool(command):
        parser.error("run needs -- and a command; list takes none")
    folder = jobs_folder()
    if args.action == "run":
        return run(args, command, folder)
    try:
        while args.watch:
            print("\033[H\033[2J" + listing(folder), flush=True)
            time.sleep(2)
    except KeyboardInterrupt:
        return 0
    print(listing(folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
