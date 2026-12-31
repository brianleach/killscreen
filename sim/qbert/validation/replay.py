#!/usr/bin/env python3
"""Replay a recorded MAME trace in the clean-room Q*bert simulator.

Traces stay under gitignored data/ or a temporary directory. This compares the
Q*bert, cube, disc, score, life, level and timer fields; enemies are not yet modelled.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from killscreen_qbert_sim import PySim

FIELDS = ["score", "lives", "level", "qbert_row", "qbert_col", "qbert_timer", "qbert_off", "on_disc", "intro"]
FIELDS += [f"cube_{i}_color" for i in range(28)]
FIELDS += [f"disc_{side}_{i}_pos" for side in ("right", "left") for i in range(7)]
FIELDS += ["qbert_x", "qbert_y"]


def build_scene(tr) -> dict:
    keys = tr["keys"].tolist()
    states = tr["states"]
    idx = {k: i for i, k in enumerate(keys)}

    def state(f: int) -> dict[str, int]:
        return {k: int(states[f, idx[k]]) for k in keys}

    s0 = state(0)
    rounds = []
    for level in sorted({state(f)["level"] for f in range(len(states))}):
        for f in range(len(states)):
            s = state(f)
            if s["level"] == level and s["qbert_row"] == 1 and s["qbert_col"] == 1 and s["qbert_timer"] == 16:
                rounds.append(
                    {
                        "color_start": s["color_start"],
                        "color_other": s["color_other"],
                        "color_target": s["color_target"],
                        "discs_right": [s[f"disc_right_{i}_pos"] for i in range(7)],
                        "discs_left": [s[f"disc_left_{i}_pos"] for i in range(7)],
                        "arrivals": [],
                        "spawn_timer": s["spawn_timer"],
                        "greens_left": s["greens_left"],
                    }
                )
                break
    return {
        "schema": 1,
        "name": "trace",
        "initial_lives": s0["lives"],
        "start_level": 0,
        "start_x_fp": (125 << 8) | 255,
        "start_y_fp": (202 << 8) | 255,
        "rounds": rounds,
        "rng_values": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    tr = np.load(args.trace)
    keys, states, actions = tr["keys"].tolist(), tr["states"], tr["actions"]
    idx = {k: i for i, k in enumerate(keys)}
    scene = build_scene(tr)
    # Round 0 spawn_timer in a trace may be stale if the recorder wrote RAM before reading.
    scene["rounds"][0]["spawn_timer"] = int(states[1, idx["spawn_timer"]]) + 1
    sim = PySim(json.dumps(scene))
    match = dict.fromkeys(FIELDS, 0)
    first = None
    total = 0
    for f, action in enumerate(actions):
        sim.step_frame(int(action))
        sm = sim.state()
        s = {k: int(states[f + 1, idx[k]]) for k in keys}
        q = sm["qbert"]
        total += 1
        diffs = []
        for key in FIELDS:
            if key == "qbert_x":
                val = q["x_fp"] >> 8
            elif key == "qbert_y":
                val = q["y_fp"] >> 8
            elif key in ("qbert_row", "qbert_col", "qbert_timer"):
                val = q[key[6:]]
            elif key == "qbert_off":
                val = int(q["off"])
            elif key == "on_disc":
                val = int(q["on_disc"])
            elif key == "intro":
                val = int(q["intro"])
            elif key.startswith("cube_"):
                val = sm["cubes"][int(key.split("_")[1])]
            elif key.startswith("disc_"):
                parts = key.split("_")
                val = sm["discs"][parts[1]][int(parts[2])]
            else:
                val = sm[key]
            if int(val) != s[key]:
                diffs.append((key, s[key], int(val)))
            else:
                match[key] += 1
        if diffs and first is None:
            first = (f + 1, diffs[:12])
    print("frames", total, "first divergence", first)
    print("full match fields", sum(v == total for v in match.values()), "/", len(FIELDS))
    bad = {k: round(v / max(total, 1), 4) for k, v in match.items() if v != total}
    if bad:
        print("partial", bad)


if __name__ == "__main__":
    main()
