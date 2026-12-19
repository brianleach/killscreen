import dataclasses
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.mame import MameBridge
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


def _record_env_game(folder, monkeypatch, frame_skip, steps):
    """Play random actions in the env while MAME records; return what the env saw."""
    real_bridge = MameBridge

    def recording_bridge(*args, **kwargs):
        record = ["-input_directory", str(folder), "-record", "game.inp"]
        return real_bridge(*args, mame_args=record, **kwargs)

    game = resolve_game("pacman")
    # The importer's first row is the first live frame, one frame before the env's.
    start = dataclasses.replace(game.start, ready_frames=game.start.ready_frames - 1)
    monkeypatch.setattr("killscreen.env.MameBridge", recording_bridge)
    env = KillscreenEnv(
        dataclasses.replace(game, start=start),
        obs_mode="pixels+ram",
        frame_skip=frame_skip,
        sticky_action_prob=0.0,
        start_delay_max_frames=0,
    )
    # A soft reset ends the recording, so start the game on the first boot.
    monkeypatch.setattr(env._bridge, "reset", lambda: None)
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
    monkeypatch.undo()
    return played, seen, states


@needs_roms
def test_recording_matches_what_the_env_played(tmp_path, monkeypatch):
    played, seen, states = _record_env_game(tmp_path, monkeypatch, frame_skip=4, steps=300)
    rows = read_recording("pacman", tmp_path / "game.inp")
    assert len(rows["states"]) == len(rows["frames"]) + 1 == len(rows["actions"]) + 1
    assert rows["downscale"] == "area"
    n = len(played)
    assert rows["actions"][:n].tolist() == played
    assert np.array_equal(rows["frames"][:n], [obs["pixels"][-1] for obs in seen])
    assert np.array_equal(rows["ram"][:n], [obs["ram"] for obs in seen])
    keys = rows["keys"].tolist()
    assert rows["states"][:n].tolist() == [[s[k] for k in keys] for s in states[:n]]
    assert states[n - 1]["score"] > 0


@needs_roms
def test_action_is_read_over_the_frames_after_the_observation(tmp_path, monkeypatch):
    # The env changes input every 2 frames, so each 4-frame row covers two
    # actions exactly: the tie goes to the newer one. Reading a frame early
    # would see three frames of older actions instead.
    played, _, _ = _record_env_game(tmp_path, monkeypatch, frame_skip=2, steps=400)
    rows = read_recording("pacman", tmp_path / "game.inp")
    assert rows["actions"][:200].tolist() == played[1::2]


@needs_roms
def test_recording_with_no_game_writes_nothing(tmp_path):
    spec = importlib.util.spec_from_file_location("import_recordings", IMPORTER)
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    record = ["-input_directory", str(tmp_path / "attract"), "-record", "game.inp"]
    with MameBridge("pacman", mame_args=record) as bridge:
        bridge.step("noop", 120)
    line = importer.convert(
        tmp_path / "attract" / "game.inp", game="pacman", downscale="area", out=tmp_path / "out"
    )
    assert "no game found" in line
    assert not (tmp_path / "out").exists()
