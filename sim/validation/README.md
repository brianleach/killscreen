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

Frightened-ghost turns need the runtime candidate table (`/tmp/rng_cand.npy` during the
recorded validation runs, or any table built by the user from their own MAME session):

```bash
PYTHONPATH=src /path/to/killscreen/.venv/bin/python sim/validation/validate.py replay \
  --board data/sim/board_l21.json \
  --route-dir /path/to/killscreen/data/plans/routes_frames_plus/L21 \
  --level 21 --random-directions /tmp/rng_cand.npy
```

The table is never committed. Boards without `random_directions` use a deterministic synthetic
fallback. For level 1 the recorder's frame 0 already contains one extra boot frame (Pac-Man at
`x=129`, house ghosts at `y=123`, `mode_timer=2`, `home_timer=2`), so `replay --level 1` builds
the sim with `new_with_start` from that recorded frame-0 snapshot unless `--fresh-start` is
passed. Only the starting positions and timers come from the snapshot; all rules run normally.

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
- `cargo test --manifest-path sim/Cargo.toml --workspace`: 31 passed. Synthetic Rust tests
  cover balanced pattern words, tunnel-pattern freezing, six-frame ghost-eat freezes with
  moving eyes, runtime frightened candidate resolution and cyclic fallback, house bobbing and
  exit, mode-timer reversal timing, and cornering reversal fixes.
- Replay against all seven recorded routes with `--random-directions /tmp/rng_cand.npy`:
  - L1: 3,314/3,314 exact frames (100.00%), all 13 compared fields 100%.
  - L2: 2,944/2,944 exact frames (100.00%).
  - L5: 2,984/2,984 exact frames (100.00%).
  - L10: 3,084/3,084 exact frames (100.00%).
  - L15: 2,777/2,777 exact frames (100.00%).
  - L20: 3,001/3,001 exact frames (100.00%).
  - L21: 3,778/3,778 exact frames (100.00%), level clear reported at frames 3,776 and 3,777.
- A 300-frame random level-21 game (`frame_skip=1`, sticky 0, start delay 0, `start_at(21)`,
  seed 0, `np.random.default_rng(42)`) matched all 13 fields on all 300 frames, including
  Pac-Man, after the cornering reversal fixes.
- Rules now modeled: balanced rotating speed words read at bit 15 (normal, frightened, tunnel,
  Elroy and Pac-Man words initialized functionally from level/role phases); tunnel speed uses
  the tunnel word while normal freezes; shared fright timer in tick slots; ghost-eat freeze
  cadence on six-frame boundaries with existing eyes moving one pixel per frozen tick; house
  half-pixel phase, waiting bobbing, release counters and dot/home timers; eyes, entering and
  return-home paths; mode-timer updates only when the fright timer is zero, reversing every
  ghost; Clyde's `>= 64` distance rule; Inky using Blinky's end-of-frame position for the
  off-screen/next-centre reference; frightened turns using candidate codes from the runtime
  table resolved cyclically; Pac-Man cornering reversal keeps the old axis adjustment when the
  reverse direction is walkable, and ignores a reverse into a wall.
- Remaining gaps outside these routes: death/level-clear freeze timing is only exercised by
  synthetic tests (no recorded route dies), and later-level/multi-life histories are still
  unobserved. The runtime random-direction table is needed for exact frightened turns; it is
  not committed and must be supplied by the caller.
