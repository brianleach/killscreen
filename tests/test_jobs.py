"""The job list, with small Python commands in place of real jobs."""

import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "jobs.py"
spec = importlib.util.spec_from_file_location("jobs", SCRIPT)
jobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jobs)

# Writes its pid and that of a child in a session of its own, then sleeps.
FAMILY = """
import os, pathlib, subprocess, sys, time
child = subprocess.Popen(["sleep", "300"], start_new_session=True)
new = pathlib.Path(sys.argv[1] + ".new")
new.write_text(f"{os.getpid()} {child.pid}")
new.rename(sys.argv[1])
time.sleep(300)
"""
# Notes its start and end, and between them waits for a file to appear.
TURN = """
import pathlib, sys, time
notes, name, go = sys.argv[1:]
def note(what):
    with open(notes, "a") as f:
        f.write(f"{what} {name}\\n")
note("start")
give_up = time.monotonic() + 300
while not pathlib.Path(go).exists() and time.monotonic() < give_up:
    time.sleep(0.02)
time.sleep(0.05)
note("end")
"""
# Its exit code is how many of the given pids still run.
LOOK = """
import sys
from pathlib import Path
stats = [Path("/proc", pid, "stat") for pid in sys.argv[1:]]
sys.exit(sum(stat.exists() and ") Z" not in stat.read_text() for stat in stats))
"""


def until(check, seconds=30):
    give_up = time.monotonic() + seconds
    while not (value := check()):
        assert time.monotonic() < give_up, "waited too long"
        time.sleep(0.02)
    return value


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class Jobs:
    def __init__(self, folder):
        self.folder = folder
        self.env = {**os.environ, jobs.FOLDER: str(folder)}
        self.env.pop(jobs.MARK, None)  # these tests may themselves run as a job
        self.started = []

    def start(self, *command, name="job", options=(), **popen):
        words = [sys.executable, SCRIPT, "run", "--name", name, *options, "--", *command]
        process = subprocess.Popen(words, env=self.env, **popen)
        self.started.append(process)
        return process

    def python(self, code, *args, **kwargs):
        return self.start(sys.executable, "-c", code, *map(str, args), **kwargs)

    def joined(self, count):
        until(lambda: self.folder.exists() and len(jobs.numbers(self.folder)) == count)

    def list(self):
        words = [sys.executable, SCRIPT, "list"]
        return subprocess.run(
            words, env=self.env, check=True, capture_output=True, text=True, timeout=30
        ).stdout


@pytest.fixture
def queue(tmp_path):
    queue = Jobs(tmp_path / "jobs")
    yield queue
    # Everything a test starts has the test's own folder in its environment. Found by that and
    # not through jobs.py, so that a broken jobs.py leaves nothing behind either.
    ours = f"{jobs.FOLDER}={queue.folder}".encode()

    def kill_ours():
        found = False
        for path in Path("/proc").glob("[0-9]*"):
            try:
                if ours in (path / "environ").read_bytes().split(b"\0"):
                    os.kill(int(path.name), signal.SIGKILL)
                    found = True
            except OSError:
                pass
        return not found

    until(kill_ours)
    for process in queue.started:
        process.wait()


@pytest.mark.parametrize("options", [(), ("--light",)])
def test_one_at_a_time_and_in_order(queue, tmp_path, options):
    notes, go = tmp_path / "notes", tmp_path / "go"
    for i in range(4):
        queue.python(TURN, notes, i, go, options=options)
        queue.joined(i + 1)
    until(notes.exists)
    go.touch()
    assert [p.wait(30) for p in queue.started] == [0] * 4
    assert notes.read_text().splitlines() == [
        f"{w} {i}" for i in range(4) for w in ("start", "end")
    ]


def test_jobs_that_join_at_once_line_up(tmp_path, monkeypatch):
    look = jobs.numbers

    def slow_look(folder):
        there = look(folder)
        time.sleep(0.1)
        return there

    monkeypatch.setattr(jobs, "numbers", slow_look)
    with ThreadPoolExecutor(4) as pool:
        joins = [pool.submit(jobs.join, tmp_path, {"kind": "heavy"}) for _ in range(4)]
    locks, ahead = zip(*(done.result() for done in joins), strict=True)
    for lock in locks:
        lock.close()
    assert sorted(ahead) == [[], [1], [1, 2], [1, 2, 3]]


def test_a_light_job_runs_beside_a_heavy_one(queue, tmp_path):
    notes, go = tmp_path / "notes", tmp_path / "go"
    heavy = queue.python(TURN, notes, "heavy", go)
    until(notes.exists)
    light = queue.python("print(1)", options=["--light"])
    assert light.wait(30) == 0
    assert heavy.poll() is None
    go.touch()
    assert heavy.wait(30) == 0


def test_a_killed_waiter_does_not_block_the_next(queue, tmp_path):
    notes, go = tmp_path / "notes", tmp_path / "go"
    for i in range(3):
        queue.python(TURN, notes, i, go)
        queue.joined(i + 1)
    queue.started[1].kill()
    queue.started[1].wait()
    go.touch()
    assert queue.started[2].wait(30) == 0
    assert notes.read_text().splitlines() == ["start 0", "end 0", "start 2", "end 2"]


def test_what_a_killed_jobs_py_leaves_is_shown_and_stopped_before_the_next(queue, tmp_path):
    family = tmp_path / "family"
    first = queue.python(FAMILY, family, name="lost")
    until(family.exists)
    pids = [int(pid) for pid in family.read_text().split()]
    first.kill()
    first.wait()
    assert all(map(alive, pids))
    text = queue.list()
    assert "no output for" in text and "WAS KILLED, 2 processes still run" in text

    # The next job itself looks whether they are gone.
    second = queue.python(LOOK, *pids, stderr=subprocess.PIPE)
    _, told = second.communicate(timeout=30)
    assert second.returncode == 0
    assert b"stopping 2 processes left by job 1 (lost)" in told
    assert "its jobs.py was killed, the next job stopped 2 processes" in queue.list()


def test_a_job_file_cut_short_does_not_block_the_list(queue):
    queue.folder.mkdir()
    (queue.folder / "1.json").write_text('{"name": "cut", "ki')
    assert queue.start("true").wait(30) == 0
    assert "heavy  job  exit 0" in queue.list()
    lock, ahead = jobs.join(queue.folder, {"kind": "light"})
    lock.close()
    assert ahead == [1]  # its jobs.py may live, so its lock is waited for


def test_a_process_that_ignores_sigterm_is_killed(monkeypatch):
    token = uuid.uuid4().hex  # not one that another run of these tests has
    monkeypatch.setattr(jobs, "GRACE", 0.5)
    code = (
        "import signal as s, time; s.signal(15, s.SIG_IGN); print(1, flush=True); time.sleep(300)"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        env={**os.environ, jobs.MARK: token},
        stdout=subprocess.PIPE,
    )
    with process:
        process.stdout.readline()
        try:
            assert jobs.stop(token) == []
            assert process.wait(10) == -signal.SIGKILL
        finally:
            process.kill()


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_signal_ends_the_whole_job_and_nothing_else(queue, tmp_path, signum):
    family = tmp_path / "family"
    other = subprocess.Popen(["sleep", "300"])
    try:
        job = queue.python(FAMILY, family)
        until(family.exists)
        pids = family.read_text().split()
        job.send_signal(signum)
        assert job.wait(30) == 128 + signum
        assert not any(map(alive, pids))
        assert other.poll() is None
        assert f"stopped by {signum.name}" in queue.list()
    finally:
        other.kill()
        other.wait()


def test_nohup_still_works(queue, tmp_path):
    notes, go = tmp_path / "notes", tmp_path / "go"
    words = ["nohup", sys.executable, SCRIPT, "run", "--name", "b", "--"]
    words += [sys.executable, "-c", TURN, notes, "1", go]
    job = subprocess.Popen(words, env=queue.env)
    queue.started.append(job)
    until(notes.exists)
    job.send_signal(signal.SIGHUP)
    time.sleep(5 * jobs.POLL)
    go.touch()
    assert job.wait(30) == 0


def test_a_signal_ends_a_waiting_job(queue, tmp_path):
    notes, go = tmp_path / "notes", tmp_path / "go"
    queue.python(TURN, notes, 0, go)
    until(notes.exists)
    waiter = queue.python(TURN, notes, 1, go)
    queue.joined(2)
    waiter.terminate()
    assert waiter.wait(30) == 143
    assert notes.read_text() == "start 0\n"
    assert "stopped while waiting" in queue.list()


def test_nothing_a_command_starts_outlives_it(queue, tmp_path):
    code = FAMILY.replace("time.sleep(300)", "")
    assert queue.python(code, tmp_path / "family").wait(30) == 0
    assert not any(map(alive, (tmp_path / "family").read_text().split()))


@pytest.mark.parametrize(
    ("command", "code"),
    [
        ([sys.executable, "-c", "raise SystemExit(7)"], 7),
        (["sh", "-c", "kill -9 $$"], 137),
        (["/no/such/command"], 127),
    ],
)
def test_the_exit_code_is_passed_on(queue, command, code):
    assert queue.start(*command).wait(30) == code
    assert f"exit {code} " in queue.list()


def test_output_goes_to_the_terminal_and_the_log(queue, tmp_path):
    code = "import os, sys; print(os.getcwd()); print(sys.argv[1:], file=sys.stderr)"
    job = queue.python(code, "--", "--name", cwd=tmp_path, stdout=subprocess.PIPE)
    shown = job.communicate(timeout=30)[0].decode()
    assert sorted(shown.splitlines()) == sorted([str(tmp_path), "['--', '--name']"])
    assert (queue.folder / "1.log").read_text() == shown


def test_a_job_goes_on_when_its_terminal_is_gone(queue, tmp_path):
    notes, go = tmp_path / "notes", tmp_path / "go"
    job = queue.python("print('x' * 100000)\n" + TURN, notes, 0, go, stdout=subprocess.PIPE)
    job.stdout.close()
    until(notes.exists)
    go.touch()
    assert job.wait(30) == 0
    assert notes.read_text() == "start 0\nend 0\n"


def test_a_reader_that_stopped_reading_holds_up_neither_a_signal_nor_the_next_job(queue, tmp_path):
    family = tmp_path / "family"
    code = "print('x' * 300000, flush=True)\n" + FAMILY
    job = queue.python(code, family, stdout=subprocess.PIPE)
    until(family.exists)
    pids = family.read_text().split()
    job.terminate()
    until(lambda: not any(map(alive, pids)))
    assert queue.start("true", name="next").wait(30) == 0
    assert "stopped by SIGTERM" in queue.list()
    # It still waits for the reader, and nothing else waits for it.
    until(lambda: job.terminate() or job.poll() is not None)
    assert job.returncode == -signal.SIGTERM
    job.stdout.close()


def test_a_job_inside_a_job_is_refused(queue):
    assert queue.start(sys.executable, SCRIPT, "run", "--name", "in", "--", "true").wait(30) == 1
    assert len(jobs.numbers(queue.folder)) == 1


def test_the_list_shows_running_waiting_and_finished_jobs(queue, tmp_path):
    assert queue.start("true", name="done").wait(30) == 0
    notes, go = tmp_path / "notes", tmp_path / "go"
    code = "print('step     40960 sps   477')\n" + TURN  # not flushed, as pretrain.py does
    queue.python(code, notes, 0, go, name="train", options=["--total", "163840"], cwd=tmp_path)
    until(notes.exists)
    queue.python(TURN, notes, 1, go, name="next")
    queue.joined(3)
    log = queue.folder / "2.log"
    text = queue.list()
    assert " s ago  step 40960 of 163840 (25%)" in text and "no output" not in text
    os.utime(log, (time.time() - 750,) * 2)
    running, rest = queue.list().split("Waiting\n")
    waiting, finished = rest.split("Finished\n")
    assert "heavy  train  running" in running
    assert "no output for 12 min  step 40960 of 163840 (25%)" in running
    assert str(tmp_path).replace(str(Path.home()), "~", 1) in running
    assert "heavy  next  waiting" in waiting
    assert "heavy  done  exit 0  ran " in finished


def test_the_list_reads_only_the_end_of_a_long_log(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "TAIL", 1000)
    (tmp_path / "1.log").write_text("step 5\n" + "later\n" * 1000)
    assert jobs.output(tmp_path, {"number": 1, "total": None}, time.time())[1] == "last line: later"


@pytest.mark.parametrize(
    ("text", "total", "shown"),
    [
        ("run a: game=dkong steps=1200000\nstep     40960 sps   477 ep\n", 1200000, "(3%)"),
        ("step 40960 sps 1\n[gate step 401408] promote=False\n", None, "step 401408"),
        ('{"update": 3000, "test_accuracy": 0.87}\n', 30000, "update 3000 of 30000 (10%)"),
        ("update 6000: best actor so far, held-out loss 0.1\n", 30000, "update 6000 of"),
        ('{"seed": 7, "steps": 752}\n{"seed": 9, "steps": 80}\n', 8, "games 2 of 8 (25%)"),
        (
            "policy: a.pt  seeds: 20\nlevel 1 cleared 9/20\n\n",
            20,
            "last line: level 1 cleared 9/20",
        ),
        ("", 20, ""),
    ],
)
def test_progress_is_read_from_what_the_scripts_print(text, total, shown):
    assert shown in jobs.progress(text, total)
    assert bool(jobs.progress(text, total)) == bool(shown)


def test_all_worktrees_share_one_list(tmp_path):
    main, other = tmp_path / "main", tmp_path / "other"
    (main / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, main / "scripts")
    env = {k: v for k, v in os.environ.items() if k not in (jobs.FOLDER, jobs.MARK)}
    who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    for words in (["init", "-q"], ["add", "."], ["commit", "-qm", "a"], ["worktree", "add", other]):
        subprocess.run(["git", *who, *words], cwd=main, check=True, env=env, capture_output=True)
    lists = []
    for tree in (main, other):
        words = [sys.executable, tree / "scripts" / "jobs.py"]
        run = [*words, "run", "--name", f"from-{tree.name}", "--", "true"]
        subprocess.run(run, cwd=tmp_path, env=env, check=True, capture_output=True, timeout=30)
    for tree in (main, other):
        words = [sys.executable, tree / "scripts" / "jobs.py", "list"]
        text = subprocess.run(words, cwd=tree, env=env, check=True, capture_output=True, text=True)
        lists.append(text.stdout)
    assert all("from-main" in text and "from-other" in text for text in lists)
    assert not (other / "data").exists()
    assert json.loads((main / "data" / "jobs" / "2.json").read_text())["name"] == "from-other"


def test_flywheel_training_is_mentioned():
    worker = "/a/flywheel/src/flywheel/backends/torch_worker.py"
    assert "pid 12)" in jobs.flywheel({3: ["bash"], 12: ["python", worker, "train", "spec.json"]})
    assert not jobs.flywheel({3: ["python", worker, "score"], 4: ["grep", "torch_worker.py train"]})
