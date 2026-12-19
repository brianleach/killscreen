import json
import subprocess
import sys
from pathlib import Path

from killscreen.text import parse_action

SCORER = Path(__file__).resolve().parents[1] / "scripts" / "flywheel_scorer.py"


def _run(payload: dict) -> str:
    proc = subprocess.run(
        [sys.executable, str(SCORER)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return lines[-1]


def test_scorer_contract_exact_and_parsed_match():
    row = {"messages": [{"role": "user", "content": "x"}], "meta": {"teacher_action": "up"}}
    assert _run({"key": "k", "row": row, "answer": "up"}) == "1.0"
    assert _run({"key": "k", "row": row, "answer": "The action is up."}) == "1.0"
    # Un-normalized row with teacher_action at top level also scores.
    raw = {"messages": [{"role": "user", "content": "x"}], "teacher_action": "up"}
    assert _run({"key": "k", "row": raw, "answer": "up"}) == "1.0"


def test_scorer_contract_mismatch_and_invalid():
    row = {"messages": [{"role": "user", "content": "x"}], "meta": {"teacher_action": "up"}}
    assert _run({"key": "k", "row": row, "answer": "left"}) == "0.0"
    assert _run({"key": "k", "row": row, "answer": "I am not sure"}) == "0.0"
    assert _run({"key": "k", "row": row, "answer": ""}) == "0.0"
    no_meta = {"messages": [{"role": "user", "content": "x"}]}
    assert _run({"key": "k", "row": no_meta, "answer": "up"}) == "0.0"


def test_scorer_output_is_last_line_score_in_unit_interval():
    row = {"messages": [], "meta": {"teacher_action": "noop"}}
    out = _run({"key": "k", "row": row, "answer": "noop"})
    score = float(out)
    assert 0.0 <= score <= 1.0


def test_parse_action_roundtrip_all_actions():
    actions = ["noop", "up", "down", "left", "right"]
    for action in actions:
        assert parse_action(f" {action.upper()} ", actions) == action
