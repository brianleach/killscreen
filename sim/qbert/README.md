# killscreen-qbert-sim

Headless Rust rules engine for research on Q*bert, with PyO3 bindings and a CLI. Read
`CLEAN_ROOM.md` first: this tree is an independent clean-room reimplementation, ships no
ROM code or assets, and loads real round data only at runtime from the user's own MAME
session.

## Status

Milestone 1 covers the Q*bert hop (35-frame cycle, 25 air frames in 8.8 fixed point with
the measured x and y steps), cube colours and scoring, discs, round clear bonuses and
timing, level progression, and the start-of-round pause. A 4,000-frame MAME trace matches
on every compared Q*bert, cube, disc, score, life, level and timer field; enemy slots,
spawning and collisions are not implemented yet.

The crate carries no real game data. Tests use `validation/synthetic_scene.json`.

## Build and test

```bash
cargo test --manifest-path sim/qbert/Cargo.toml --workspace
cd sim/qbert/py && VIRTUAL_ENV=../../../../.venv ../../../../.venv/bin/maturin develop
```

## Python environment

`killscreen_qbert_sim.PySim` takes a scene JSON, exposes `state()`, `state_json()`,
`from_json()`, `clone()`, `reset()`, `step(action, frames)` and `step_frame(action)`.
Actions are 0 noop, 1 up_right, 2 down_right, 3 down_left, 4 up_left.

## Validation

```bash
PYTHONPATH=src .venv/bin/python sim/qbert/validation/replay.py \
  data/sim/qbert/trace.npz
```

Traces and real round data stay under gitignored `data/` or a temporary directory.
