import dataclasses
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.mame import MameBridge, MameBridgeError
from killscreen.recordings import held_action, read_recording, recorded_set

IMPORTER = Path(__file__).resolve().parents[1] / "scripts" / "import_recordings.py"

needs_roms = pytest.mark.skipif(
    not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set"
)


def test_held_action_prefers_the_newer_direction():
    game = resolve_game("pacman")
    noop, up, left = 0, 1, 3
    assert held_action(game, [], ["up"], up) == noop
    assert held_action(game, ["coin", "up"], [], noop) == up
    assert held_action(game, ["left", "up"], ["up"], up) == left
    assert held_action(game, ["left", "up"], ["left", "up"], left) == left


def test_recorded_set_rejects_other_files(tmp_path):
    path = tmp_path / "game.inp"
    path.write_bytes(b"not a recording")
    with pytest.raises(ValueError, match="not a MAME input recording"):
        recorded_set(path)


def _record_env_game(path, frame_skip, steps):
    """Play random actions in the env while MAME records; return what the env saw."""
    game = resolve_game("pacman")
    # The importer's first row is the first live frame, one frame before the env's.
    start = dataclasses.replace(game.start, ready_frames=game.start.ready_frames - 1)
    env = KillscreenEnv(
        dataclasses.replace(game, start=start),
        obs_mode="pixels+ram",
        frame_skip=frame_skip,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
        record=path,
    )
    try:
        obs, _ = env.reset(seed=0)
        rng = np.random.default_rng(0)
        played, seen, states = [], [], [env.last_state]
        for _ in range(steps):
            played.append(int(rng.integers(5)))
            seen.append(obs)
            obs, *_ = env.step(played[-1])
            states.append(env.last_state)
    finally:
        env.close()
    return played, seen, states


@needs_roms
def test_recording_matches_what_the_env_played(tmp_path):
    played, seen, states = _record_env_game(tmp_path / "game.inp", frame_skip=4, steps=300)
    rows = read_recording("pacman", tmp_path / "game.inp")
    assert len(rows["states"]) == len(rows["frames"]) + 1 == len(rows["actions"]) + 1
    assert rows["downscale"] == "area"
    n = len(played)
    assert rows["actions"][:n].tolist() == played
    assert np.array_equal(rows["frames"][:n], [obs["pixels"][-1] for obs in seen])
    assert np.array_equal(rows["ram"][:n], [obs["ram"] for obs in seen])
    keys = rows["keys"].tolist()
    assert rows["states"].tolist() == [[s[k] for k in keys] for s in states]
    assert states[-1]["score"] > 0


@needs_roms
def test_action_is_read_over_the_frames_after_the_observation(tmp_path):
    # The env changes input every 2 frames, so each 4-frame row covers two
    # actions exactly: the tie goes to the newer one. Reading a frame early
    # would see three frames of older actions instead.
    played, _, _ = _record_env_game(tmp_path / "game.inp", frame_skip=2, steps=400)
    rows = read_recording("pacman", tmp_path / "game.inp")
    assert rows["actions"][:200].tolist() == played[1::2]


@needs_roms
def test_recording_with_no_game_writes_nothing(tmp_path):
    spec = importlib.util.spec_from_file_location("import_recordings", IMPORTER)
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    with MameBridge("pacman", record=tmp_path / "attract" / "game.inp") as bridge:
        bridge.step("noop", 120)
    line = importer.convert(
        tmp_path / "attract" / "game.inp", game="pacman", downscale="area", out=tmp_path / "out"
    )
    assert "no game found" in line
    assert not (tmp_path / "out").exists()


@needs_roms
def test_a_recorded_game_starts_at_power_on(tmp_path):
    env = KillscreenEnv("pacman", start_delay_max_frames=0, record=tmp_path / "game.inp")
    try:
        env.reset(seed=0)
    finally:
        env.close()
    start = env.game.start
    frames = start.boot_frames + start.coin_frames + start.coin_gap_frames
    frames += start.start_frames + start.ready_frames
    playback = ["-input_directory", str(tmp_path), "-playback", "game.inp"]
    with MameBridge("pacman", inputs=env.game.inputs, mame_args=playback) as bridge:
        values, _, _ = bridge.step("noop", frames, reads=env._reads)
    assert env.game.decode_state(values) == env.last_state


@needs_roms
def test_a_game_recorded_without_drawing_replays_the_same(tmp_path):
    env = KillscreenEnv("pacman", obs_mode="maze", record=tmp_path / "game.inp")
    assert not env._bridge.draw
    states = []
    try:
        env.reset(seed=0)
        for action in np.random.default_rng(0).integers(5, size=200):
            env.step(int(action))
            states.append(env.last_state)
    finally:
        env.close()
    reads, seen = env._reads, []
    playback = ["-input_directory", str(tmp_path), "-playback", "game.inp"]
    with MameBridge("pacman", inputs=env.game.inputs, mame_args=playback) as bridge:
        while states[0] not in seen:
            seen.append(env.game.decode_state(bridge.step("noop", 1, reads=reads)[0]))
        for state in states[1:]:
            assert env.game.decode_state(bridge.step("noop", 4, reads=reads)[0]) == state


@needs_roms
def test_a_second_game_on_the_same_process_is_refused(tmp_path):
    env = KillscreenEnv("pacman", record=tmp_path / "game.inp")
    try:
        env.reset(seed=0)
        with pytest.raises(MameBridgeError, match="holds one game"):
            env.reset(seed=1)
    finally:
        env.close()


def test_what_a_recording_cannot_hold_is_refused(tmp_path):
    path = tmp_path / "game.inp"
    bridge = MameBridge("pacman", rom_path="roms", record=path)
    with pytest.raises(MameBridgeError, match="a loaded state would not replay"):
        bridge.load_state("start")
    with pytest.raises(MameBridgeError, match="written memory would not replay"):
        bridge.write({0x4C00: 1})
    with pytest.raises(ValueError, match="trackball"):
        MameBridge("centiped", rom_path="roms", axes=resolve_game("centiped").axes, record=path)


def test_close_waits_for_mame_to_write_the_recording(tmp_path):
    waits = []

    class Running:
        def poll(self):
            return None

        def wait(self, timeout):
            waits.append(timeout)

    for record, wait in ((None, 5), (tmp_path / "game.inp", 60.0)):
        bridge = MameBridge("pacman", rom_path="roms", record=record)
        bridge._proc = Running()
        bridge.close()
        assert waits.pop() == wait


def _run_eval_policy(monkeypatch, *words):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(IMPORTER.parent)
    import eval_policy

    monkeypatch.setattr(sys, "argv", ["eval_policy.py", "--policy", "random", *words])
    eval_policy.main()


def _evaluate(monkeypatch, folder, *more):
    _run_eval_policy(monkeypatch, "--max-steps", "40", "--record", str(folder), *more)


@needs_roms
def test_workers_play_the_games_one_env_plays(tmp_path, monkeypatch):
    episodes = []
    for workers in ("1", "2"):
        out = tmp_path / f"{workers}.json"
        words = ["--seeds", "3-6", "--max-steps", "40", "--sticky-action-prob", "0.25"]
        _run_eval_policy(monkeypatch, *words, "--workers", workers, "--out", str(out))
        episodes.append(json.loads(out.read_text())["episodes"])
    assert episodes[0] == episodes[1]
    assert "recording" not in episodes[0][0]


@needs_roms
@pytest.mark.parametrize("workers", ["1", "2"])
def test_eval_policy_stops_when_the_mark_is_out_of_reach(tmp_path, monkeypatch, capsys, workers):
    # Nobody clears level 1 in 40 steps.
    words = ["--seeds", "3-10", "--max-steps", "40", "--sticky-action-prob", "0.25"]
    words += ["--workers", workers, "--out", str(tmp_path / "out.json")]
    _run_eval_policy(monkeypatch, *words)
    full = json.loads((tmp_path / "out.json").read_text())
    assert "mark" not in full
    capsys.readouterr()
    _run_eval_policy(monkeypatch, *words, "--mark", "level1_clears", "7")
    stopped = json.loads((tmp_path / "out.json").read_text())
    played = len(stopped["episodes"])
    assert 2 <= played <= 3  # the other worker may be in a game
    assert all(episode in full["episodes"] for episode in stopped["episodes"])
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == stopped["mark"]
    assert printed[-1].startswith(f"STOPPED EARLY after {played} of 8 games, NOT a full result")
    assert f"seeds: {played} " in printed[0]


def test_eval_policy_refuses_a_mark_it_cannot_judge(monkeypatch, capsys):
    for words, message in (
        (["--mark", "level1_clears", "21"], "21 games cannot be asked of 20"),
        (["--mark", "level1_clears", "2", "--video", "x.mp4"], "the game that --video is to show"),
    ):
        with pytest.raises(SystemExit):
            _run_eval_policy(monkeypatch, *words)
        assert message in capsys.readouterr().err


@needs_roms
@pytest.mark.parametrize("workers", ["1", "2"])
def test_eval_policy_records_every_game(tmp_path, monkeypatch, workers):
    folder, out = tmp_path / "inputs", tmp_path / "out.json"
    more = ["--seeds", "3-5", "--workers", workers, "--out", str(out)]
    _evaluate(monkeypatch, folder, *more)
    episodes = json.loads(out.read_text())["episodes"]
    named = {e["seed"]: e["recording"] for e in episodes}
    assert named == {seed: str(folder / f"pacman_{seed}.inp") for seed in (3, 4, 5)}
    for episode in episodes:
        rows = read_recording("pacman", episode["recording"])
        score = rows["keys"].tolist().index("score")
        assert rows["states"][-1][score] == episode["score"] > 0
        assert len(rows["actions"]) == episode["steps"] == 40


def test_eval_policy_does_not_overwrite_a_recording(tmp_path, monkeypatch):
    path = tmp_path / "pacman_4.inp"
    path.write_bytes(b"kept")
    with pytest.raises(SystemExit, match="does not overwrite: .*pacman_4.inp"):
        _evaluate(monkeypatch, tmp_path, "--seeds", "3-4")
    assert [p.read_bytes() for p in tmp_path.iterdir()] == [b"kept"]


def test_eval_policy_refuses_to_record_a_seed_twice(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="every seed only once"):
        _evaluate(monkeypatch, tmp_path, "--seeds", "3,3")
