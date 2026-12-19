"""Killscreen scorer for Flywheel's `eval.metric: command`.

Flywheel runs this once per eval row after the model server has stopped:
  - JSON on stdin: {"key", "row": {"messages": [...], "meta": {...}}, "answer"}
  - last non-empty stdout line: a score in [0, 1]

Score: 1.0 when the action parsed from the model's reply matches the PPO
teacher's action stored in row.meta.teacher_action, else 0.0. Invalid or
unparseable replies score 0.0. This is the gate metric; real gameplay is
measured separately by scripts/gameplay_eval.py.
"""

from __future__ import annotations

import json
import sys

from killscreen.text import parse_action

ACTIONS = ["noop", "up", "down", "left", "right"]


def score_row(row: dict, answer: str) -> float:
    # Flywheel normalizes rows to {"messages": ..., "meta": {extra keys}}.
    meta = row.get("meta") or {}
    teacher = meta.get("teacher_action") or row.get("teacher_action")
    predicted = parse_action(answer or "", ACTIONS)
    return 1.0 if predicted is not None and predicted == teacher else 0.0


def main() -> None:
    payload = json.load(sys.stdin)
    row = payload.get("row") or {}
    answer = payload.get("answer") or ""
    print(score_row(row, answer))


if __name__ == "__main__":
    main()
