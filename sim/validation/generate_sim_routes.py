#!/usr/bin/env python3
"""Generate per-level simulator route states for levels 1-20.

Clean-room note: boards, routes and generated state arrays are runtime data from
the user's own MAME session and must stay under a gitignored ``data/`` directory or
a temporary directory. Never commit them.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import record_traces  # noqa: E402
import validate  # noqa: E402


def _safe_output_dir(path: Path) -> Path:
    resolved = path.resolve()
    allowed = [
        (HERE.parents[1] / "data").resolve(),
        Path(tempfile.gettempdir()).resolve(),
    ]
    if any(part == "data" for part in resolved.parts):
        allowed.append(resolved)
    for root in allowed:
        try:
            resolved.relative_to(root)
            return resolved
        except ValueError:
            continue
    raise SystemExit(
        f"refusing to write real route states outside data/ or a temp dir: {path}"
    )


def _sim_state(sim: Any) -> dict[str, Any]:
    raw = sim.state_json()
    if isinstance(raw, str):
        return json.loads(raw)
    if isinstance(raw, dict):
        return raw
    raise TypeError(f"unexpected state_json result: {type(raw).__name__}")


def _row(state: dict[str, Any], getters: dict[str, Any]) -> list[int]:
    return [int(getters[key](state)) for key in record_traces.TRACE_KEYS]


def generate_level(
    sim_class: Any,
    board: dict[str, Any],
    level: int,
    route_path: Path,
    start_state: dict[str, Any] | None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    getters = validate._trace_getters()
    board_text = json.dumps(board)
    if start_state is not None:
        sim = sim_class.new_with_start(board_text, level, json.dumps(start_state))
    else:
        sim = sim_class(board_text, level)
    states = [_row(_sim_state(sim), getters)]
    actions: list[int] = []
    route = np.load(route_path).reshape(-1)
    for action in route:
        result = sim.step(int(action), 1)
        if isinstance(result, str):
            result = json.loads(result)
        actions.append(int(action))
        state = _sim_state(sim)
        states.append(_row(state, getters))
        if int(state["dots_eaten"]) == 244 and int(state["level_substate"]) != 3:
            break
    return list(record_traces.TRACE_KEYS), np.asarray(states, dtype=np.int64), np.asarray(
        actions, dtype=np.int64
    )


def verify_against_trace(
    keys: list[str],
    states: np.ndarray,
    trace_path: Path,
) -> dict[str, Any]:
    trace = np.load(trace_path, allow_pickle=True)
    trace_keys = [str(key) for key in trace["keys"].tolist()]
    trace_states = np.asarray(trace["states"], dtype=np.int64)
    column = {key: index for index, key in enumerate(trace_keys)}
    common = [key for key in keys if key in column]
    rows = min(len(states), len(trace_states))
    first_diff: dict[str, Any] | None = None
    exact = 0
    for row in range(rows):
        bad: dict[str, dict[str, int]] = {}
        for key in common:
            expected = int(trace_states[row, column[key]])
            actual = int(states[row, keys.index(key)])
            if expected != actual:
                bad[key] = {"expected": expected, "actual": actual}
        if bad:
            if first_diff is None:
                first_diff = {"frame": row, "fields": bad}
        else:
            exact += 1
    return {
        "rows_compared": rows,
        "exact_rows": exact,
        "fields": len(common),
        "first_diff": first_diff,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--random-directions", type=Path, default=None)
    parser.add_argument("--l1-states", type=Path, default=None)
    parser.add_argument("--l1-keys", type=Path, default=None)
    parser.add_argument("--traces", type=Path, default=None)
    parser.add_argument("--levels", default="1-20")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    import killscreen_sim

    sim_class = getattr(killscreen_sim, "Sim", None) or getattr(killscreen_sim, "PySim", None)
    if sim_class is None:
        raise RuntimeError("killscreen_sim has neither Sim nor PySim")
    board = json.loads(args.board.read_text())
    if args.random_directions is not None:
        flat = np.asarray(np.load(args.random_directions)).reshape(-1)
        board["random_directions"] = [int(value) & 3 for value in flat.tolist()]

    start_state = None
    if args.l1_states is not None and args.l1_keys is not None:
        states = np.load(args.l1_states, allow_pickle=True)
        keys = [str(key) for key in np.load(args.l1_keys, allow_pickle=True).tolist()]
        start_state = validate.route_start_state(states, keys)

    levels = list(range(int(args.levels.split("-")[0]), int(args.levels.split("-")[1]) + 1))
    out_root = _safe_output_dir(args.out_root)
    report: list[dict[str, Any]] = []
    for level in levels:
        keys, states, actions = generate_level(
            sim_class,
            board,
            level,
            args.routes / f"L{level}.npy",
            start_state if level == 1 else None,
        )
        folder = out_root / f"L{level}"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "keys.npy", np.array(keys, dtype=object))
        np.save(folder / "states.npy", states)
        np.save(folder / "actions.npy", actions)
        entry: dict[str, Any] = {
            "level": level,
            "frames": int(len(states)),
            "actions": int(len(actions)),
            "last_substate": int(states[-1, keys.index("level_substate")]),
            "last_dots_eaten": int(states[-1, keys.index("dots_eaten")]),
        }
        if args.traces is not None:
            trace_path = args.traces / f"route_L{level}.npz"
            if trace_path.exists():
                entry["trace"] = verify_against_trace(keys, states, trace_path)
        report.append(entry)
        print(json.dumps(entry), flush=True)
    if args.json_out is not None:
        validate._safe_output_path(args.json_out).write_text(
            json.dumps(report, indent=2) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
