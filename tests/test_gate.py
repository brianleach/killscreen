import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

spec = importlib.util.spec_from_file_location(
    "gate", Path(__file__).resolve().parents[1] / "scripts" / "gate.py"
)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


@pytest.mark.parametrize("candidate, champion", [(21, None), (None, 21)])
def test_both_nets_start_on_the_candidates_level(tmp_path, monkeypatch, candidate, champion):
    meta = {"game": "pacman", "obs_mode": "maze_turns", "frame_skip": 4, "until_ready": False}
    meta |= {"stack_frames": 4, "downscale": "area", "obs_size": [84, 84]}
    paths = {tmp_path / "new.pt": candidate, tmp_path / "old.pt": champion}
    for path in paths:
        path.touch()
    monkeypatch.setattr(
        gate,
        "load_checkpoint",
        lambda path, device: (None, meta | {"start_level": paths[Path(path)]}),
    )
    started = []

    def evaluate(game, policy, seeds, *, start_level, **kw):
        started.append(start_level)
        metrics = ("highest_level", "screens_cleared", "score", "dots_eaten", "ghosts_eaten")
        return {f"mean_{name}": 1.0 for name in metrics}

    monkeypatch.setattr(gate, "evaluate_policy", evaluate)
    new, old = paths
    monkeypatch.setattr(sys, "argv", ["gate.py", "--candidate", str(new), "--champion", str(old)])
    gate.main()
    assert started == [candidate, candidate]
