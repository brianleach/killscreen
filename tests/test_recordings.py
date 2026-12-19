import os

import numpy as np
import pytest

from killscreen.env import KillscreenEnv, resolve_game
from killscreen.mame import MameBridge
from killscreen.recordings import held_action, read_recording, recorded_set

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


@needs_roms
def test_recording_matches_what_the_env_played(tmp_path, monkeypatch):
    real_bridge = MameBridge

    def recording_bridge(*args, **kwargs):
        record = ["-input_directory", str(tmp_path), "-record", "game.inp"]
        return real_bridge(*args, mame_args=record, **kwargs)

    monkeypatch.setattr("killscreen.env.MameBridge", recording_bridge)
    env = KillscreenEnv(
        "pacman", obs_mode="pixels+ram", sticky_action_prob=0.0, start_delay_max_frames=0
    )
    # A soft reset ends the recording, so start the game on the first boot.
    monkeypatch.setattr(env._bridge, "reset", lambda: None)
    try:
        env.reset(seed=0)
        rng = np.random.default_rng(0)
        played, states = [], []
        for _ in range(60):
            action = int(rng.integers(5))
            for _ in range(5):
                states.append(env.last_state)
                played.append(action)
                env.step(action)
    finally:
        env.close()

    monkeypatch.undo()
    rows = read_recording("pacman", tmp_path / "game.inp")
    assert len(rows["states"]) == len(rows["frames"]) + 1 == len(rows["actions"]) + 1
    keys = rows["keys"].tolist()
    replayed = [dict(zip(keys, s, strict=True)) for s in rows["states"].tolist()]
    # The importer starts on the first live frame, the env a little later.
    offset = next(i for i, s in enumerate(replayed) if s["dots_eaten"] > 0) - next(
        i for i, s in enumerate(states) if s["dots_eaten"] > 0
    )
    n = len(states) - 5
    assert replayed[offset + n - 1]["score"] == states[n - 1]["score"] > 0
    agree = np.mean(rows["actions"][offset : offset + n] == np.array(played[:n]))
    assert agree > 0.75
