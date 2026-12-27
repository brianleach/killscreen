# Validation

Clean-room validation compares `killscreen_sim` with states recorded from the user's own MAME
session. Real boards, states and traces stay under gitignored `data/` or a temporary directory;
committed tests use synthetic boards only. Never commit a real board JSON, state dump, trace,
recording, ROM file or maze artwork. The extractor refuses to write a real board outside
gitignored `data/` or a temporary directory.

## Harness

`validate.py` has two commands:

```bash
# Build a real board at runtime from MAME at displayed level 21.
# Needs the main checkout's env package and a ROM path. The output is gitignored.
KILLSCREEN_ROM_PATH=/path/to/roms \
PYTHONPATH=src \
/path/to/killscreen/.venv/bin/python sim/validation/validate.py extract \
  --out data/sim/board_l21.json

# Replay the recorded level 21 route one action per frame and compare with MAME states.
# Needs killscreen_sim built from sim/py into the Python environment.
PYTHONPATH=src \
/path/to/killscreen/.venv/bin/python sim/validation/validate.py replay \
  --board data/sim/board_l21.json \
  --route-dir /path/to/killscreen/data/plans/routes_frames_plus/L21
```

`--route-dir` defaults to `data/plans/routes_frames_plus/L21` under `KILLSCREEN_DATA` or the
sibling `killscreen` checkout. `replay` accepts `--json-out` for a machine-readable report.

The replay report gives match counts and rates for `pacman_x`, `pacman_y`, each ghost's `x` and
`y`, `dots_eaten`, `score` and `lives`, plus the first frame where any field differs. State 0
is compared with the sim's initial state; each following recorded state is compared after
stepping one action for one frame.

To build the Python module:

```bash
cd sim/py
/path/to/killscreen/.venv/bin/maturin develop
```

The binding currently exposes the class as `PySim`; the harness accepts either `Sim` or
`PySim`.

## Board schema mapping

The board JSON follows `sim/core/src/board.rs`. Extraction from a live level 21 session maps:

- `width = 28`, `height = 31`, row-major `tiles` read from VRAM at `0x4040` with stride 32,
  width 28, row offset 1.
- `0x10` dot, `0x14` energizer, `0x40` floor. `0xfc`/`0xfd` are the ghost house only in the
  connected component that holds the ghosts starting inside it; the same tile codes in wall
  art outside the playable maze become `wall`. The two center tiles above the house are
  `door`; all other tiles are `wall`.
- `tile_x_offset = -2`, `tile_y_offset = -1` from the game definition.
- `pacman_start` and `ghost_starts` are pixel positions from the decoded initial state, in
  Blinky, Pinky, Inky, Clyde order.
- `ghost_house` coordinates are tiles: `min`/`max` are the inclusive house interior bounds,
  `door` is the right-hand center door tile on the exit column, and `exit` is the tile directly
  above it. At level 21 this gives house `[11, 13]..[16, 15]`, door `[14, 12]`, exit
  `[14, 11]`.
- `tunnel`, `no_up_tiles` and `scatter_targets` hold the functional Pac-Man rules, in tile
  coordinates. Columns increase to the left, matching `tile_x_offset = -2`.

The real board generated during validation is under gitignored `data/sim/` and is never
committed. Committed tests use `synthetic_board.json`, a 7x5 made-up board.

## Tests

```bash
PYTHONPATH=src /path/to/killscreen/.venv/bin/python -m pytest sim/validation -q
```

`test_synthetic.py` imports `killscreen_sim` with `pytest.importorskip` and exercises the
synthetic board plus the pure board-mapping helper on a synthetic tilemap. No ROM or real maze
is needed.

## Last run (Dec 27, 2026)

- Live board extraction at displayed level 21 succeeded: 28x31, 244 dots/energizers, house
  `[11, 13]..[16, 15]`, door `[14, 12]`, exit `[14, 11]`, written to gitignored
  `data/sim/board_l21.json`.
- `pytest sim/py/tests sim/validation -q`: 6 passed (bindings, synthetic board smoke test and
  synthetic tilemap mapping test).
- `cargo test --manifest-path sim/Cargo.toml --workspace`: 32 passed (including synthetic
  tests for tunnel slow entry/clamping, tunnel phase shift, Clyde's target tile, energizer
  freeze and Elroy phase handling).
- Replay against the recorded level-21 route: **3,778/3,778 exact frames (100.00%)**, all
  compared fields at 100% (`pacman_x/y`, `blinky_x/y`, `pinky_x/y`, `inky_x/y`, `clyde_x/y`,
  `dots_eaten`, `score`, `lives`), first divergence: none. The sim reports level clear at
  frames 3,776 and 3,777, matching the recorded route ending.
- Tunnel slow traversal is modeled as entering on the first slow-zone pixel (clamping normal
  movement at that pixel), a 63-frame 50% traversal with entry-phase reset from the entry
  frame's normal phase, one-time tunnel speed-pattern shift per ghost, and base-speed normal
  phase advance while slow. Ghosts pre-decide the turn at the next tile center using that
  tile for Clyde's distance check. Energizer freeze and Elroy phase handling follow the
  observed route behavior.
- Remaining gaps outside this route: frightened-ghost randomness, eyes-to-house micro-pathing,
  death/level-clear freeze timing, and unobserved multi-level/tunnel histories.
