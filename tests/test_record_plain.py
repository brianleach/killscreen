import os
import sys
from pathlib import Path

import numpy as np
import pytest

from killscreen.dkongjr_chains_route import on_chains, plain_walk
from killscreen.dkongjr_electric_route import on_electric
from killscreen.dkongjr_electric_rules import rules_way as electric_way
from killscreen.dkongjr_jungle_route import on_jungle
from killscreen.dkongjr_jungle_rules import rules_way
from killscreen.dkongjr_later_chains import later_way, on_later_chains
from killscreen.dkongjr_spring_route import on_springboard
from killscreen.dkongjr_spring_rules import spring_way
from killscreen.env import resolve_game

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import record_plain  # noqa: E402


def test_a_policy_needs_a_share_and_the_view(monkeypatch, tmp_path, capsys):
    args = ["record_plain.py", "--screen", "jr_chains", "--seeds", "1-1", "--out", str(tmp_path)]
    for alone in (["--policy", "net.pt"], ["--policy-share", "0.5"]):
        monkeypatch.setattr(sys, "argv", args + alone)
        with pytest.raises(SystemExit):
            record_plain.main()
        assert "go together" in capsys.readouterr().err
    monkeypatch.setattr(record_plain, "load_checkpoint", lambda path: (None, {"obs_mode": "maze"}))
    with pytest.raises(ValueError, match="plays from maze"):
        record_plain.play(
            1, view="jr_chains", out=tmp_path, policy="net.pt", policy_share=0.5, random_share=0
        )


@pytest.mark.skipif(not os.environ.get("KILLSCREEN_ROM_PATH"), reason="KILLSCREEN_ROM_PATH not set")
@pytest.mark.parametrize(
    ("view", "in_play", "way"),
    [
        ("jr_chains", on_chains, plain_walk),
        ("jr_jungle", on_jungle, rules_way),
        ("jr_springboard", on_springboard, spring_way),
        ("jr_later_chains", on_later_chains, later_way),
        ("jr_electric", on_electric, electric_way),
        ("jr_springboard_later", on_springboard, spring_way),
    ],
)
def test_the_label_is_the_plain_ways_move_whoever_plays(tmp_path, view, in_play, way):
    game = record_plain.play(
        629950, view=view, out=tmp_path, policy=None, policy_share=0, random_share=1
    )
    rows = {p.stem: np.load(p) for p in (tmp_path / "629950").glob("*.npy")}
    assert game["steps"] == len(rows["actions"]) == len(rows["held"]) == len(rows["states"]) - 1
    assert np.isnan(rows["scores"]).all()
    names, keys = resolve_game("dkongjr").action_names(), rows["keys"].tolist()
    states = [dict(zip(keys, row, strict=True)) for row in rows["states"].tolist()[:-1]]
    wanted = [
        names.index(way(s, names[h])) if in_play(s) else 0
        for s, h in zip(states, rows["held"], strict=True)
    ]
    assert rows["actions"].tolist() == wanted
    assert (rows["actions"][:-1] != rows["held"][1:]).mean() > 0.3
