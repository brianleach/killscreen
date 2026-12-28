# killscreen-dkong-sim

Headless Rust rules engine for research on Donkey Kong, with PyO3 bindings and a CLI. Read
`CLEAN_ROOM.md` first: this tree is an independent clean-room reimplementation, ships no ROM
code or assets, and loads real screen geometry only at runtime from the user's own MAME
session.

## Layout

- `core/`: scene schema, fixed-point state, movement, jump, ladder, fall, death, score and
  level/screen helpers, `Sim`.
- `py/`: PyO3 module `killscreen_dkong_sim` built with maturin.
- `cli/`: `killscreen-dkong-sim` command line tool.
- `validation/`: synthetic scene and validation entry points. Real scenes, states and traces
  stay under gitignored `data/` or a temporary directory.

## Build and test

```bash
cargo test --manifest-path sim/dkong/Cargo.toml --workspace
cargo run --manifest-path sim/dkong/Cargo.toml -p killscreen-dkong-sim-cli -- --help
cd sim/dkong/py && ../../../.venv/bin/maturin develop
```

From the repository root, the Python env tests use the synthetic scene:

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_dkong_sim_env.py \
  sim/dkong/py/tests sim/dkong/validation -q
```

## Scene data

A scene JSON is runtime data with functional geometry only: world bounds, spawn point,
platforms (including slopes), ladders, items (hazard, collectible, goal), bonus and RNG
starting values. Real scene packs are never committed. Committed tests use
`validation/synthetic_scene.json`, a tiny made-up scene.

## State

The state is plain serde JSON: frame, phase, level, screen, score, lives, bonus, difficulty,
Mario's 8.8 fixed-point position and motion state, explicit RNG bytes, collected flags and
the done flag. Cloning a `Sim`, or round-tripping scene plus state JSON, restores the exact
game state. Positions are fixed-point so frame comparisons and save states are exact.

## Python environment

`killscreen.dkong_sim_env.SimDkongEnv` wraps the PyO3 module with the same eight actions as
`games/dkong.toml`, sticky actions, randomized start delay, frame skip, temp-dir save/load,
flat `info` fields and `last_state`. Milestone 1 exposes a canonical normalized `state`
observation of 20 float32 values:

- Mario x and y within the world bounds, horizontal speed, launch speed, facing, on ladder,
  jumping, jump frame count, past apex, fell flag, landing pause, alive flag.
- Score, level, lives, bonus left, bonus start, difficulty, phase and collected share.

`reset(options={"state": name, "frames": n})` restores a saved state and advances it `n`
noop frames. Real Donkey Kong view adapters and training wrappers come in later milestones.

## Milestone status

Milestone 1 covers synthetic movement, jump arc, wall bounce, landing pause, ladders,
15-pixel fall death, hazards, collectibles, extra life at 7000, goal clear, death/respawn,
game over, RNG ticking, level/screen tables, save/load, CLI and the Gymnasium env contract.
The bonus overflow helper returns 4 at level 22. Screen mechanics and MAME trace validation
come next.
