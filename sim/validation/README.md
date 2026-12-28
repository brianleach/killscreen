# Validation

Clean-room validation compares `killscreen_sim` with states recorded from the user's own MAME
session. Real boards, states and traces stay under gitignored `data/` or a temporary directory;
committed tests use synthetic boards only. Never commit a real board JSON, state dump, trace,
recording, ROM file or maze artwork. The extractor refuses to write a real board outside
gitignored `data/` or a temporary directory.

## Harness

`validate.py` has commands for route replay, frame-level trace replay and step-level trace
replay; `validate_fullgame.py` replays the full deterministic route to the kill screen;
`record_traces.py` records frame/step traces from the user's MAME session.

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

# Replay a step-level policy trace: each held action is held for frames-per-step frames.
PYTHONPATH=src \
/path/to/killscreen/.venv/bin/python sim/validation/validate.py replay-trace \
  --board data/sim/board_l21.json \
  --trace /path/to/killscreen/data/sim/policy_death_720000.npz \
  --level 21 --frames-per-step 4

# Replay a trace recorded after a noop start delay (state 0 is after the delay).
PYTHONPATH=src \
/path/to/killscreen/.venv/bin/python sim/validation/validate.py replay-trace \
  --board data/sim/board_l21.json \
  --trace /path/to/killscreen/data/sim/policy_delay3_720000.npz \
  --level 21 --frames-per-step 4 --start-delay 3

# Another delayed trace with a 20-frame noop start delay.
PYTHONPATH=src \
/path/to/killscreen/.venv/bin/python sim/validation/validate.py replay-trace \
  --board data/sim/board_l21.json \
  --trace /path/to/killscreen/data/sim/policy_720001.npz \
  --level 21 --frames-per-step 4 --start-delay 20

# A 18-frame delayed trace that ends on the last life.
PYTHONPATH=src \
/path/to/killscreen/.venv/bin/python sim/validation/validate.py replay-trace \
  --board data/sim/board_l21.json \
  --trace /path/to/killscreen/data/sim/policy_720021.npz \
  --level 21 --frames-per-step 4 --start-delay 18

# A 30-frame delayed trace for the 2908-state policy run.
PYTHONPATH=src \
/path/to/killscreen/.venv/bin/python sim/validation/validate.py replay-trace \
  --board data/sim/board_l21.json \
  --trace /path/to/killscreen/data/sim/policy_720024.npz \
  --level 21 --frames-per-step 4 --start-delay 30 \
  --random-directions /tmp/rng_cand.npy
```

Batch traces named `data/sim/policy_<seed>.npz` carry their own `delay` field; pass that
value as `--start-delay` and use the runtime frightened-turn table for exact turns.

`--route-dir` defaults to `data/plans/routes_frames_plus/L21` under `KILLSCREEN_DATA` or the
sibling `killscreen` checkout. `replay` and `replay-trace` accept `--json-out` for a
machine-readable report.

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

`replay-trace` compares every state in the trace against the decoded sim state after stepping
each `held` action for `frames-per-step` frames. `--start-delay` applies that many noop frames
before comparing trace state 0, matching traces recorded after a delayed start. It reports every
trace field, including the five MAME sprite registers (`blinky_sprite`/`pinky_sprite`/
`inky_sprite`/`clyde_sprite` and `pacman_sprite`), `death_flag`, `level_substate`,
`mode_timer`, `home_timer`, `game_state`, `credits`, release counters, Elroy flags, ghost states
and frightened flags.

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
  coordinates. Columns increase to the left, matching `tile_x_offset = -2`. The top scatter
  targets use row `-4` (`[[2, -4], [25, -4], [0, 31], [27, 31]]`); the earlier row `-3`
  board data caused a Pinky tie-break mismatch late in the death trace.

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

- `cargo test --manifest-path sim/Cargo.toml --workspace`: 61 passed. Synthetic Rust tests
  cover death animation timing (including the late-slot 7/8-frame phase), delayed life loss at
  age 220, death substates 4/6/9/10, game-over substates 6/7 and the game-over end at age
  341, game-over counter preservation and parity refresh, actor freeze/zeroing/reset,
  mode-timer-based resume thresholds, initial in-house ghost sprites, ghost sprite
  planned-direction preview timing, death display-direction updates before the age 227
  override, tunnel speed-pattern priority over a zero-fright slot, post-death dot-counter
  reset only when Clyde is actually released, paused death home-timer gating, ghost sprite
  parity clock in substates 4/6/12, wrap-aware sprite phase and movement direction,
  mode-phase transition target choice, collision sprite preview direction, collision after
  house movement restoring house ghosts and Elroy state, slot-0 immediate and slot-1 deferred
  Clyde dot release, dot-release and home-timer Elroy clear timing, energizer-last-dot level
  clear, level-clear substate 12 parity and sprite direction updates, zero-fright planned
  direction only for ghosts newly reversed by that event, delayed zero-fright reversals not
  consuming an extra RNG draw, the next-level live start keeping the initial ghost sprite
  frame, non-game-over death preserving release counters through age 221 and resetting them
  at age 225, the deterministic frightened fallback candidate, Blinky's projected tile for
  Inky using the simulated tick direction and left-side wrap special case, and level-clear
  substates through the next-level reset.
- `pytest sim/py/tests sim/validation -q`: 6 passed (bindings, synthetic board smoke test and
  synthetic tilemap mapping test).
- Replay against all seven recorded routes with `--random-directions /tmp/rng_cand.npy`:
  - L1: 3,314/3,314 exact frames (100.00%), all 13 compared fields 100%.
  - L2: 2,944/2,944 exact frames (100.00%).
  - L5: 2,984/2,984 exact frames (100.00%).
  - L10: 3,084/3,084 exact frames (100.00%).
  - L15: 2,777/2,777 exact frames (100.00%).
  - L20: 3,001/3,001 exact frames (100.00%).
  - L21: 3,778/3,778 exact frames (100.00%), level clear reported at frames 3,776 and 3,777.
- Replay against all 21 policy traces matched every state and all 43 fields 100%, with no
  skipped fields and no first divergence, both with
  `replay-trace --random-directions /tmp/rng_cand.npy` and without a runtime table (the
  deterministic fallback candidate reproduces the recorded zero-fright planned choices):
  - `policy_death_720000.npz` (delay 0): 701/701 states exact. Checked at frame granularity
    over the full 2,800-frame trace, all 43 fields matched every frame including both deaths
    and resets. Both deaths (step 220 caught by Pinky and step 525 caught by Blinky) match
    freeze, animation flags, lives loss, reset and resume timing, including play after both
    resets through step 700.
  - `policy_delay3_720000.npz` (delay 3): 1481/1481 states exact. Checked at frame granularity
    over the full 5,920-frame trace, all 43 fields matched every frame. The trace covers the
    delayed level-21 start, tunnel reversal timing, both deaths, the post-death dot-counter
    period, and the level-clear transition into the next level.
  - `policy_720001.npz` (delay 20): 1915/1915 states exact. Checked at frame granularity over
    the full 7,656-frame trace, all 43 fields matched every frame. The trace covers a
    mode-phase transition while ghosts are between tile centres, a death collision with a
    pending planned direction, two post-death Elroy activations, and the level-clear
    transition.
  - `policy_720021.npz` (delay 18): 1339/1339 states exact. Checked at frame granularity over
    the full 5,352-frame trace, all 43 fields matched every frame. The trace covers a Clyde
    dot-counter release on a house-bobbing phase, its deferred house movement and Elroy
    activation, and the final game-over death substates.
  - `policy_720024.npz` (delay 30): 2908/2908 states exact. Checked at frame granularity over
    the full 11,632-frame trace, all 43 fields matched every frame (500,004/500,004 field
    comparisons).
  - Batch traces, each replayed with its own `delay` field: `policy_720030.npz` (delay 23)
    1145/1145; `policy_720041.npz` (delay 16) 1329/1329; `policy_720048.npz` (delay 2)
    1353/1353; `policy_720057.npz` (delay 16) 1316/1316; `policy_720058.npz` (delay 28)
    2370/2370; `policy_720063.npz` (delay 15) 2165/2165; `policy_720072.npz` (delay 20)
    1962/1962; `policy_720075.npz` (delay 10) 1628/1628; `policy_720084.npz` (delay 29)
    1199/1199; `policy_720086.npz` (delay 22) 1400/1400; `policy_720097.npz` (delay 2)
    1320/1320; `policy_720065.npz` (delay 8) 1885/1885; `policy_720070.npz` (delay 25)
    1957/1957; `policy_720051.npz` (delay 20) 1555/1555; `policy_720014.npz` (delay 19)
    1747/1747; `policy_720056.npz` (delay 16) 1610/1610. The last three were recorded from
    MAME with the same level-21 sticky-0.25 greedy-policy procedure and include bonus-fruit
    scoring: 720051 and 720056 eat the 5,000-point Key on level 21, and 720014 eats the Key
    after the second spawn.
  - Frame-level all-43 checks against saved MAME dumps also matched every frame:
    `policy_death_720000` 120,400/120,400; `policy_delay3_720000` 254,560/254,560;
    `policy_720001` 329,208/329,208; `policy_720021` 230,136/230,136;
    `policy_720024` 500,004/500,004; `policy_720058` 407,468/407,468;
    `policy_720075` 279,844/279,844; `policy_720084` 206,056/206,056.
- Death/life model: collision sets `death_flag` to the caught ghost number (1..4), freezes
  actors, and keeps incrementing `mode_timer`/`home_timer`. At age 60 (or 61 when the
  collision happened in the second tick slot) ghosts move to `(0,0)` and `death_flag` steps
  through 5..16. At age 220 the life is lost, positions are zeroed and
  `level_substate` goes 4; ages 221/222/223 set substates 6/9/10 and `died_in_level`; age 225
  clears `death_flag` and resets `mode_timer`/`home_timer` plus the release counters; age 228
  resets actors and patterns
  (Blinky at the exit pixel, house ghosts waiting with house phase 0, Pac-Man in a two-tick
  pause); play resumes when the post-death counter reaches
  `118 - ((mode_timer_at_death % 6 + 1) % 6)` frames after age 225. `home_timer` advances on
  normal frames with an executed Pac-Man tick (unless food resets it) and on death frames.
  Scatter target row `-4` fixes Pinky's tie at the top corridor during post-reset scatter.
  On the last life, the game-over branch sets substate 6 at age 221, substate 7 at ages
  222/223, and substate 0 with `game_state=1` at age 341; it preserves release counters,
  updates ghost sprite parity and refreshes sprites, and the sim keeps stepping until that
  final game state.
- Sprite model: ghost sprites use `128 + direction*8 + parity*4` with direction order
  Right/Down/Left/Up; their direction uses the one-tile `planned_dir` preview with the
  one-frame lag, and the shared parity toggles every 8 qualifying frames (substates 3, 4, 6
  and 12 with previous `mode_timer > 0`), resetting at age 227. The collision frame computes
  ghost sprite directions from the planned preview before freezing. Death frames update ghost
  display directions before the age 227/230 overrides. Level-clear frames update ghost display
  directions and sprites through the hide transition and advance parity in substate 12. Ghost
  sprites force `128` at age 227, and use the initial special directions `[Left, Down, Up, Up]`
  from age 230. Pac-Man's sprite direction lags the movement direction by one frame; the mouth
  phase advances with moved pixel slots, resets on turns/reversals, forces half-open on dot
  frames and closed on pause frames, and has a 208..252 death animation plus reset sprites at
  ages 227/229/230.
- Rules tightened by the delayed and batch traces: the tunnel speed pattern takes precedence
  over the zero-fright slot; ghost target selection uses the next mode phase on the frame of a
  phase change while the reversal request applies at frame end; the collision frame computes
  ghost sprite directions from the planned preview; a collision after house movement restores
  in-house ghosts and Elroy flags to the pre-house-move snapshot; the post-death global dot
  counter resets only when Clyde is actually released by the dot counter; a Clyde dot-counter
  release begins leaving the house immediately on slot 0 and is deferred to the end of the
  release frame on slot 1, while non-Clyde dot releases remain immediate; Elroy suspension
  clears in house movement even on a no-move phase, at different points for slot-0 dot
  release, slot-1 dot release, and home-timer release; an energizer eaten as the last dot
  starts the level-clear state; Blinky's projected tile for Inky uses the simulated tick's
  direction and projects on the right side of the tunnel while keeping the left-side stale
  tile special case; a zero-fright event uses the frightened planned choice only for ghosts
  newly reversed by that event, while a reversal deferred past the energizer frame for a
  centred ghost on the second tick in chase consumes one RNG draw when it happens but plans
  from the normal target; boards without a runtime frightened-turn table use the
  deterministic fallback candidate `((old_rng * 5 + 2) & 3)`; a non-game-over death preserves
  release counters through age 221 and resets them at age 225; death home-timer increments
  wait for Pac-Man's eating pause;
  the death animation 7/8-frame phase depends on whether the collision happened in the second
  tick slot; the ghost sprite parity clock runs through substates 4, 6 and 12 and stops at
  9/10; tunnel wrapping uses the actual wrapped pixel delta for sprite phase and movement
  direction; game over uses substates 6 and 7 through age 223 and enters substate 0 with game
  state 1 at age 341; and level clear runs through substates 12..36, actor reset, and the
  next-level dot reset, with the ghost-hide transition aligned to the six-frame cadence at
  frame mod 6 == 5 after at least 117 frames. Bonus fruit spawns after 70 and 170 dots eaten
  at the tile below the ghost house, is worth 100/300/500/700/1000/2000/3000/5000 points on
  levels 1-7 and the 5000-point Key from level 8 on, is eaten when Pac-Man enters its tile
  (including the 10,000-point extra life), and disappears on a 600-frame timer, a lost life,
  or level clear while the spawn stage persists across deaths.
- Remaining gaps: the level-clear transition timing is pinned at the level 20 to 21 boundary
  by the delayed traces and the level-21 route and was not separately recorded on other
  levels; MAME's bonus-fruit lifetime varied between about 540 and 600 frames across
  recorded spawns while the sim uses a fixed 600-frame lifetime; and the runtime
  frightened-turn table is still required for exact frightened turns and is never committed.
  The mouth-phase gap was closed in the follow-up below.

## Full-game and levels 1-20 validation (Dec 27, 2026)

Built the isolated extension without touching the shared venv module:

```bash
maturin build --manifest-path sim/py/Cargo.toml \
  --interpreter /path/to/killscreen/.venv/bin/python --out /tmp/fullgame_wheel
mkdir -p /tmp/fullgame_mod && (cd /tmp/fullgame_mod && unzip -o /tmp/fullgame_wheel/*.whl)
```

Runtime data (never committed) was placed under gitignored `data/sim/`: the kill-screen
tilemap (`extract-kill`) and MAME traces under `data/sim/traces/`.

### Full-game deterministic route

```bash
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=/path/to/killscreen/src \
  /path/to/killscreen/.venv/bin/python sim/validation/validate_fullgame.py extract-kill \
  --out data/sim/kill_screen_tiles.json

PYTHONPATH=/tmp/fullgame_mod:src \
  /path/to/killscreen/.venv/bin/python sim/validation/validate_fullgame.py replay \
  --board /path/to/killscreen/data/sim/board_l21.json \
  --routes /path/to/killscreen/data/routes \
  --kill-tiles data/sim/kill_screen_tiles.json \
  --random-directions /tmp/rng_cand.npy \
  --l1-states /path/to/killscreen/data/plans/routes_frames_plus/L1/states.npy \
  --l1-keys /path/to/killscreen/data/plans/routes_frames_plus/L1/keys.npy \
  --expected data/sim/mame_fullgame_grid_expected.json --json-out data/sim/fullgame_report.json
```

Result: reached level 256 (raw 255, kill screen live), 0 deaths, 4 lives, score 668,800,
`dots_eaten=0`, `dots_remaining=244`, 1,045,787 frames. MAME replay of the same routes:
reached 256, lives 4, score 668,800, deaths 0, raw VRAM bytes 121 `0x10` and 2 `0x14`.
The simulator board dot mask has 120 dots and 2 energizers, matching MAME's 28x31
tilemap grid (120 dots, 2 energizers); MAME's raw VRAM count is 121 because one `0x10`
sits in the off-grid stride byte at column 7, offset 0 (the board schema covers the
31 visible rows only). All other full-game fields match.

Simulator fixes for full-game: level parameters now update at level increment and live
start; level-clear actor reset/zero/sprite sequence at deltas 118/120/121/122/123 and live
frame at delta 234 (or intermission end); personal release counters reset at level
increment; intermission substate timing for levels after 2, 5, 9, 13, 17 reaches live start;
kill-screen board tiles swap at level 256 via optional runtime `kill_screen_tiles`;
level-clear Pac-Man sprite is the closed mouth in the current facing direction.

### Level traces (all 43 fields, frame-level)

`record_traces.py` recorded per-frame traces from MAME at each level: route traces for
levels 1-20 (levels 2, 5, 9, 13, 17 stop at level-clear onset before intermission), plus
fresh random/sticky policy traces at levels 1, 5, 10, 15, 20, a level-2 fruit trace
(route prefix to 70 dots, steered through the fruit at center pixel 128,148), a level-5
noop trace to game over (3 deaths and resets, truncated before attract-mode animation),
and a level-21 route trace for the 21 to 22 transition.

Commands:

```bash
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=/path/to/killscreen/src \
  /path/to/killscreen/.venv/bin/python sim/validation/record_traces.py route \
  --level L --route /path/to/killscreen/data/routes/L{n}.npy \
  --out data/sim/traces/route_L{n}.npz

PYTHONPATH=/tmp/fullgame_mod:src \
  /path/to/killscreen/.venv/bin/python sim/validation/validate.py replay-frame-trace \
  --board /path/to/killscreen/data/sim/board_l21.json \
  --trace data/sim/traces/route_L{n}.npz --level n \
  --random-directions /tmp/rng_cand.npy
```

Route trace results (exact frames / compared, all 43 fields):

- L1: 3,666/3,666 (100%). L2: 2,944/2,944 (100%). L3: 3,390/3,390 (100%).
  L4: 3,348/3,348 (100%). L5: 2,984/2,984 (100%). L6: 3,402/3,402 (100%).
  L7: 6,246/6,246 (100%). L8: 6,246/6,246 (100%). L9: 2,687/2,687 (100%).
  L10: 3,438/3,438 (100%). L11: 3,450/3,450 (100%). L12: 3,432/3,432 (100%).
  L13: 3,078/3,078 (100%). L14: 3,498/3,498 (100%). L15: 3,132/3,132 (100%).
  L16: 3,132/3,132 (100%). L17: 3,320/3,320 (100%). L18: 3,132/3,132 (100%).
  L19: 3,354/3,354 (100%). L20: 3,354/3,354 (100%).
  L21 transition: 4,128/4,128 (100%).
- Fruit traces L2 (`fruit_L2`, `fruit_left_L2`, `fruit_rev_L2`): 785/785, 918/918 and
  817/817 (100%) all 43 fields, including the exact fruit score jump when Pac-Man is at
  (128,148). MAME eats fruit only at the fruit center pixel, not on entering its tile.
- Noop trace L5: 2,405/2,405 (100%) all 43 fields, covering three deaths, death animations,
  resets and game-over substates up to the final game state frame.
- Random/sticky policy traces at L1/L5/L10/L15/L20 (4-frame steps): 739/739, 591/591,
  700/700, 588/588 and 585/585 exact states (100%) across all 43 fields.

Follow-up fixes closing the earlier gaps:

- Ghost house movement uses the global house-move phase; a side ghost revived from eyes
  during a move frame gets the same-frame house step (x=143, facing Right, phase 0) and
  otherwise waits at home (x=144, facing Down, phase 8). Blinky revival stays at y=127 with
  phase 0. A side ghost revived while a ghost-eat freeze is active starts unreleased and
  waits for the normal release logic. A collision on a house-move frame restores in-house
  ghosts and Elroy state to the pre-house-move snapshot.
- Ghost sprite direction display: in-house ghosts use last movement direction except during
  the two-frame revival grace; out-of-house ghosts keep the previous facing after exit or
  revival; pending-eyes cleared during a freeze draws the default eyes picture 128 on the
  next frozen frame; the special eaten-ghost score sprite in slot 1 displaces Pinky's normal
  sprite into the Pac-Man slot while shown and restores it when the score sprite ends.
- Pac-Man mouth/facing: ghost-eat freeze and dot/energizer pause hold buffered turns until
  the first unfrozen or unpaused movement frame; eyes/entering/returning ghosts keep moving
  during ghost-eat freeze; mouth phase advances along the facing axis, corner-reversal turns
  reset phase to `(2 - phase) & 7`, and house revival keeps the revived facing for two frames.
- Personal ghost release counters survive a lost life (only the global dot counter resets);
  level clear still resets all counters. Fresh level-1 starts place Blinky at the house exit
  pixel (x=128); snapshot starts (route L1) still use the recorded frame-0 positions.
- Fruit uses exact center pixel; snapshot starts can carry sprite clock/phase and skip the
  initial sprite frame; kill-screen tiles replace the board at level 256.

### Simulator route data (levels 1-20)

`generate_sim_routes.py` replays the deterministic per-frame routes from
`data/routes/L1..L20.npy` through the simulator and writes per-level
`states.npy`, `keys.npy` and `actions.npy` in the same 43-key trace layout as the MAME
route data, compatible with `killscreen.sim_planner.RouteData`. Output stays under
gitignored `data/` or a temporary directory and is never committed.

```bash
PYTHONPATH=/tmp/fullgame_mod:src \
  /path/to/killscreen/.venv/bin/python sim/validation/generate_sim_routes.py \
  --board /path/to/killscreen/data/sim/board_l21.json \
  --routes /path/to/killscreen/data/routes \
  --out-root /path/to/killscreen/data/plans/sim_routes \
  --random-directions /tmp/rng_cand.npy \
  --l1-states /path/to/killscreen/data/plans/routes_frames_plus/L1/states.npy \
  --l1-keys /path/to/killscreen/data/plans/routes_frames_plus/L1/keys.npy \
  --traces data/sim/traces --json-out data/sim/sim_routes_report.json
```

Generated L1..L20 states matched the recorded MAME route traces for every compared row and
all 43 fields (L1 3,314, L2 2,944, L3 3,035, L4 2,993, L5 2,984, L6 3,051, L7 5,895,
L8 5,895, L9 2,687, L10 3,084, L11 3,097, L12 3,078, L13 3,078, L14 3,143, L15 2,777,
L16 2,777, L17 3,320, L18 2,777, L19 3,001, L20 3,001 rows). Each folder ends at clear
onset (`level_substate=12`, `dots_eaten=244`) and has `actions = frames - 1`. The generated
L1/L2 shapes match the existing `routes_frames_plus` folders; `RouteData` loaded every level
with 20 feature columns and non-empty tile runs. The script does not write
`maze_turns_plus.npy` because simulator `state_json` does not expose VRAM/tilemap bytes
needed by `TurnsPlusView`; `RouteData` builds its own feature table from `states.npy` and
`keys.npy`.

Using `SimRoutePlanner` on lower levels:

```python
from killscreen.sim_planner import evaluate_seed
result = evaluate_seed(
    seed=1234,
    board="data/sim/board_l21.json",
    route_dir="data/plans/sim_routes/L10",
    level=10,
    obs_mode="maze",
    # planner options as usual
)
```

Pass the same `level` to `SimPacmanEnv`/`evaluate_seed` and the matching
`sim_routes/L{level}` folder. Short 20-step runs on levels 1, 2, 5, 10, 15 and 20 all chose
valid actions and recorded route hits (22 to 35 per 20 steps). Note that route L1 begins
from the recorded one-boot-frame-in snapshot (`mode_timer=2`, Pac-Man x=129), while a fresh
`SimPacmanEnv(level=1)` starts at frame 0 (`mode_timer=1`, Pac-Man x=128); `RouteData`
nearest-state matching still finds route states, but frame-0 matching is not exact.

### Tests

```bash
cargo test --manifest-path sim/Cargo.toml --workspace
# 81 passed: core lib 56 (10 new synthetic tests in the follow-up),
# core integration 9+3, search 7, CLI 6
PYTHONPATH=/tmp/fullgame_mod:src /path/to/killscreen/.venv/bin/python \
  -m pytest sim/validation sim/py/tests -q
# 6 passed
ruff check sim/validation
# All checks passed
```

Full-game replay after the follow-up fixes remained identical: reached 256 (raw 255,
kill screen live), 0 deaths, 4 lives, score 668,800, `dots_eaten=0`, `dots_remaining=244`,
1,045,787 frames, matching MAME on all compared fields (grid mask 120 dots/2 energizers;
raw VRAM has one extra off-grid `0x10` padding byte).

Existing validation remained 100%: seven recorded routes (L1, L2, L5, L10, L15, L20, L21)
and all 21 level-21 policy traces across all 43 fields.

### Remaining gaps

- Intermission animation actor positions/sprites (substates 32/33 and the 510-636 frame
  waits after levels 2, 5, 9, 13, 17) are not frame-exact; live start state and full-game
  final match, and route traces for those levels stop at clear onset.
- After game over (`game_state=1`) MAME continues attract-mode sprite animation; the sim
  stops at the final game state.
- The runtime frightened-turn table (`/tmp/rng_cand.npy`) is required for exact frightened
  turns and is never committed.

## Follow-up: zero-fright RNG, level transitions, and planner chains (Dec 28, 2026)

### Fixes

- Removed the extra RNG draw from a delayed zero-fright reversal. MAME does not consume an
  additional random number when a centred ghost on the second tick in chase reverses on the
  frame after an energizer; the reversal plans from the normal target without touching the
  RNG pointer. This fixes the level-20 seed 720003 divergence, where the simulator's RNG had
  been one ahead at step 109 (frame 446, 42 dots eaten) and the planner's later frightened
  choices drifted. The `zero_fright_pending_rng` state and its guards are gone.
- Forced the initial ghost sprite frame on the settled live frame after a level transition.
  `initialize_level_start(false)` sets `force_initial_sprite_frame`, and
  `ghost_display_dirs()` uses the initial `[Left, Down, Up, Up]` sprite directions on that
  frame. The flag is cleared after the sprite pass in `finish_sprites_live`,
  `finish_sprites_collision` and `finish_sprites_death`. This removes the one-frame ghost
  sprite mismatch at the level 20 to 21 transition (previously seen in seed 720000 at step
  997).

### Validation results

Rebuilt the isolated extension from the updated `sim/core` and replayed all existing
runtime traces against the real MAME recordings. Reports and traces stay under gitignored
`data/sim/`.

- Frame traces, all 43 fields: all 21 route traces (L1 to L21) matched 100%; the three L2
  fruit traces matched 785/785, 918/918 and 817/817; the L5 noop trace matched
  2,405/2,405; the L5 random frame trace matched 2,361/2,361; and all policy frame traces
  matched 100% except `policy_level2_seed700002_frame.npz` (7,729/8,365, first difference
  at frame 7,729 in intermission substate 32). `policy_level2_seed700003_frame.npz`
  matched 1,481/1,481.
- Step traces, all 43 fields: all 5 random traces matched 100% (739/739, 591/591, 700/700,
  588/588, 585/585). All 10 non-level-2 policy step traces matched 100%; the two level-2
  policy step traces first diverge in intermission substates:
  `policy_level2_seed700002.npz` 1,933/2,092 (first at step 1,933) and
  `policy_level2_seed700003.npz` 3,661/3,821 (first at step 3,661).
- Full-game deterministic route replay remained identical: reached level 256 (raw 255,
  kill screen live), 0 deaths, 4 lives, score 668,800, `dots_eaten=0`, `dots_remaining=244`,
  1,045,787 frames, matching MAME on all compared fields.
- Greedy policy evaluation at levels 1, 2, 5, 10, 15 and 20 (seeds 700000-700004, sticky
  0.25, start delay 0-30, frame skip 4): all 30 seeds matched MAME exactly on cleared,
  steps and lives lost. Level means (cleared/5, mean lives lost, mean steps): L1 5/5, 1.0,
  2072.2; L2 5/5, 1.6, 2187.2; L5 2/5, 2.4, 2123.8; L10 5/5, 1.0, 1494.4; L15 1/5, 2.6,
  1336.4; L20 3/5, 1.8, 1311.0.
- Closed-loop Rust planner against live MAME, per level (levels 1, 2, 5, 10, 15, 20, 21;
  seeds 720000-720004; sticky 0.25; start delay 30; frame skip 4; max steps 5,000; runtime
  frightened-turn table; `--continue-on-mismatch`):

  ```bash
  KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=/tmp/fullgame_mod:src \
    /path/to/killscreen/.venv/bin/python sim/validation/validate_planner_mame.py \
    --board /path/to/killscreen/data/sim/board_l21.json \
    --routes-root /path/to/killscreen/data/plans/sim_routes \
    --l21-route-dir /path/to/killscreen/data/plans/routes_frames_plus/L21 \
    --levels 1,2,5,10,15,20,21 --seeds 720000-720004 \
    --sticky 0.25 --start-delay-max-frames 30 --frame-skip 4 --max-steps 5000 \
    --workers 5 --random-directions /tmp/rng_cand.npy --continue-on-mismatch \
    --json-out data/sim/mame_planner_validation_720000_720004.json
  ```

  All 35 games cleared (5/5 on every level). Mean lives lost and mean steps: L1 0.0,
  1037.8; L2 0.0, 1482.6; L5 0.0, 1132.6; L10 0.4, 1010.0; L15 0.2, 1013.8; L20 0.4,
  1136.8; L21 0.2, 1689.2. State match rates: L1 5,194/5,194 (100%), L2 6,618/7,418
  (89.2154%), L5 5,048/5,668 (89.0614%), L10 5,055/5,055 (100%), L15 5,074/5,074 (100%),
  L20 5,689/5,689 (100%), L21 8,451/8,451 (100%); total 41,129/42,549 (96.66%). Every
  L2/L5 mismatch occurs in intermission substates 32, 33, 34 or 36 after the level clear
  (first mismatch at steps 886 and 945); all live play matched.
- Longer closed-loop MAME planner chain, levels 20 through 22 (seeds 720000-720004; sticky
  0.25; start delay 30; frame skip 4; max steps 8,000; runtime frightened-turn table;
  `--continue-on-mismatch`):

  ```bash
  KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=/tmp/fullgame_mod:src \
    /path/to/killscreen/.venv/bin/python sim/validation/validate_planner_mame.py \
    --board /path/to/killscreen/data/sim/board_l21.json \
    --routes-root /path/to/killscreen/data/plans/sim_routes \
    --l21-route-dir /path/to/killscreen/data/plans/routes_frames_plus/L21 \
    --chain-start-level 20 --chain-stop-level 22 --seeds 720000-720004 \
    --sticky 0.25 --start-delay-max-frames 30 --frame-skip 4 --max-steps 8000 \
    --random-directions /tmp/rng_cand.npy --continue-on-mismatch \
    --json-out data/sim/mame_planner_chain_20_22_720000_720004.json
  ```

  Results by seed (level: cleared, lives lost, steps): 720000: L20 0, 967; L21 0, 1206;
  L22 0, 1707 (3,880 steps total); 720001: L20 1, 1060; L21 2, 807 (not cleared, 1,867
  steps); 720002: L20 0, 1315; L21 0, 1165; L22 0, 1475 (3,955 steps); 720003: L20 0,
  1232; L21 0, 1388; L22 0, 1581 (4,201 steps); 720004: L20 1, 1110; L21 1, 1397; L22 0,
  1363 (3,870 steps). Level 20 cleared in 5/5 games, level 21 in 4/5, level 22 in 4/4 games
  that reached it (4/5 of all games), with 5 lives lost across all chains. All 17,778
  compared states (17,773 steps plus initial states) matched MAME exactly (100%), across
  13 level transitions, proving multi-board transfer from level 20 through level 22.

### Remaining gap: intermission cutscene animation

Intermission cutscene actor positions/sprites and timers (substates 32/33/34/36 and the
510-636 frame waits after levels 2, 5, 9, 13 and 17) are still not frame-exact. MAME moves
Pac-Man and the ghosts through the cutscene and updates timers; the simulator keeps the
placeholder positions and frozen actors during those substates. The mismatches are confined
to the intermission substates and do not affect cleared, steps or lives: all 30 greedy
policy seeds match MAME on those metrics, live play in the per-level planner runs matches
100%, and the level 20 to 22 chain (which has no intermission after levels 20 or 21) is
100% exact across all 17,778 states. Route traces for levels 2, 5, 9, 13 and 17 stop at
clear onset, and the level-2 policy traces above first diverge only once the intermission
begins.

### Tests

```bash
cargo test --manifest-path sim/Cargo.toml --workspace
# 93 passed: core lib 60 (including the two new synthetic tests for the zero-fright RNG
# and next-level initial sprite frame), core integration 3 and 9, search 7, CLI 14
PYTHONPATH=/tmp/fullgame_mod:src /path/to/killscreen/.venv/bin/python -m pytest \
  tests/test_sim_fullgame.py tests/test_sim_planner_rust.py tests/test_sim_planner.py \
  tests/test_sim_validation_mame.py tests/test_sim_train.py sim/validation sim/py/tests -q
# 50 passed
ruff check sim/validation tests/test_sim_*.py scripts/eval_sim_levels.py
# All checks passed
```

## MAME closed-loop Rust planner chain from level 1 (Dec 28, 2026)

Added per-level state-match accounting to `validate_planner_mame.py`:
`play_closed_loop` now reports `states_compared`, `exact_states`,
`exact_state_rate`, `mismatched_steps` and `mismatch_substates` in each level record,
so a chain run shows live-play and intermission match rates separately. Synthetic tests
cover the exact-match sum invariants and an incomplete level after a stopped mismatch.

Command (runtime reports stay under gitignored `data/sim/`):

```bash
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=/tmp/fullgame_mod:src \
  /path/to/killscreen/.venv/bin/python sim/validation/validate_planner_mame.py \
  --board /path/to/killscreen/data/sim/board_l21.json \
  --routes-root /path/to/killscreen/data/plans/sim_routes \
  --l21-route-dir /path/to/killscreen/data/plans/routes_frames_plus/L21 \
  --chain-start-level 1 --chain-stop-level 10 --seeds 720000-720001 \
  --sticky 0.25 --start-delay-max-frames 30 --frame-skip 4 --max-steps 12000 \
  --random-directions /tmp/rng_cand.npy --continue-on-mismatch \
  --json-out data/sim/mame_planner_chain_1_10_720000_720001.json
```

The isolated wheel was rebuilt from commit `41c15cd` with
`maturin build --release --interpreter /path/to/killscreen/.venv/bin/python
--out /tmp/fullgame_wheel`, then unpacked to `/tmp/fullgame_mod`.

### Results

Wall time for the two-seed chain was 7:05.57 (425.6 s total; 184.955 s for seed 720000
and 238.885 s for seed 720001). Both seeds cleared levels 1 through 10 (20/20 levels),
with 3 lives lost in total and 22,806 steps. Across both seeds 21,806 of 22,808 states
matched MAME exactly (95.61%).

Seed 720000 (delay 3): 10/10 cleared, 0 lives lost, 11,640 steps, 11,141/11,641 exact
states (95.7048%), 500 mismatched steps, first mismatch at step 1998.

| Level | Cleared | Lives lost | Steps | Exact/compared | Rate | Mismatch substates |
|---|---|---|---|---|---|---|
| 1 | yes | 0 | 925 | 926/926 | 100% | none |
| 2 | yes | 0 | 1231 | 1072/1231 | 87.0837% | 32:152, 33:6, 35:1 |
| 3 | yes | 0 | 1004 | 975/1004 | 97.1116% | 36:29 |
| 4 | yes | 0 | 1001 | 1001/1001 | 100% | none |
| 5 | yes | 0 | 1203 | 1079/1203 | 89.6924% | 32:122, 34:1, 36:1 |
| 6 | yes | 0 | 1054 | 1026/1054 | 97.3435% | 36:28 |
| 7 | yes | 0 | 881 | 881/881 | 100% | none |
| 8 | yes | 0 | 1875 | 1875/1875 | 100% | none |
| 9 | yes | 0 | 1637 | 1506/1637 | 91.9976% | 32:123, 33:7, 35:1 |
| 10 | yes | 0 | 829 | 800/829 | 96.5018% | 36:29 |

Seed 720001 (delay 20): 10/10 cleared, 3 lives lost (1 on level 3, 1 on level 7, 1 on
level 10), 11,166 steps, 10,665/11,167 exact states (95.5046%), 502 mismatched steps,
first mismatch at step 1975.

| Level | Cleared | Lives lost | Steps | Exact/compared | Rate | Mismatch substates |
|---|---|---|---|---|---|---|
| 1 | yes | 0 | 1057 | 1058/1058 | 100% | none |
| 2 | yes | 0 | 1077 | 917/1077 | 85.1439% | 32:152, 33:7, 36:1 |
| 3 | yes | 1 | 1158 | 1129/1158 | 97.4957% | 36:29 |
| 4 | yes | 0 | 1220 | 1220/1220 | 100% | none |
| 5 | yes | 0 | 1125 | 1001/1125 | 88.9778% | 32:123, 36:1 |
| 6 | yes | 0 | 931 | 902/931 | 96.8851% | 36:29 |
| 7 | yes | 1 | 1101 | 1101/1101 | 100% | none |
| 8 | yes | 0 | 959 | 959/959 | 100% | none |
| 9 | yes | 0 | 1372 | 1241/1372 | 90.4519% | 32:123, 33:7, 36:1 |
| 10 | yes | 1 | 1166 | 1137/1166 | 97.5129% | 36:29 |

All divergences were in intermission substates 32, 33, 34, 35 and 36 after levels 2, 5
and 9; live play resynchronized at the next level and matched MAME 100% on levels 1, 4,
7 and 8, and outside those substates on every other level. No live-play divergence or
route-switch failure occurred across the 1 to 2 through 10 to 11 transitions.

### Tests

```bash
PYTHONPATH=/tmp/fullgame_mod:src /path/to/killscreen/.venv/bin/python -m pytest \
  tests/test_sim_fullgame.py tests/test_sim_planner_rust.py tests/test_sim_planner.py \
  tests/test_sim_validation_mame.py tests/test_sim_train.py sim/validation sim/py/tests -q
# 50 passed
ruff check sim/validation tests/test_sim_fullgame.py tests/test_sim_planner_rust.py \
  tests/test_sim_planner.py tests/test_sim_validation_mame.py tests/test_sim_train.py \
  scripts/eval_sim_levels.py
# All checks passed
```

## Early-turn buffering and sticky-actions kill screen (Dec 28, 2026)

Early-turn buffering lets the planner request a path's next turn direction while Pac-Man is
still approaching when that direction is blocked at the current tile and every tile before
the turn tile. The Python planner and Rust path rollouts share the rule; it is skipped when
Pac-Man's current direction is blocked at a wall, checked through `pacman_dir` in
`SimPacmanEnv` state. Rollout batches can also use `--threads`.

- Level 21 simulator, sticky 0.25, delay 30, seeds 760000-760099:
  - default adaptive planner: 100/100 cleared, 99 zero-death, 0.01 lives lost/board,
    mean 822 steps;
  - common random + always 24 trials: 100/100 zero-death, mean 841 steps.
- Full 235-board simulator from level 21: seed 760200 reached level 256 with 1 death,
  3 lives left, score 656,000 (201,265 steps); seed 760203 reached level 256 with 2 deaths;
  seed 760202 failed at level 216 after 3 deaths. Full boot seed 760201 reached level 256
  with 3 deaths, 1 life left, score 699,500.
- Live MAME level 21, seeds 720000-720004: 5/5 zero-death clears, mean 816.6 steps,
  4,088/4,088 states exact.
- Live MAME chain levels 21-255, seed 760200: all 235 boards cleared exactly, level 256
  reached with 1 death and score 656,000; 201,296/201,297 states matched, the mismatch at
  step 31 of the level-256 kill screen.
- Live MAME full boot, seed 760201, with `kill_screen_tiles` extracted by
  `validate_fullgame.py extract-kill` and `--continue-on-mismatch`: all 255 boards cleared,
  live play exact outside intermission substates 32-36, score 699,500 and 1 life at level
  256 matching the simulator; level 256 matched 30 states then diverged on continued play
  of the garbled board.
- Learned policy: DAgger rounds and fine-tunes did not reliably improve
  `pac21_sticky_best.pt`; a 500k PPO run reached 24/80 simulator clears against 18/80 for
  the base and 8/20 MAME clears against 5/20 on seeds 738010-738029, but the fresh
  simulator block was flat and the MAME difference is within noise.

Remaining gaps: intermission substate animation and continued play on the level-256
kill screen are not frame-exact. The kill-screen tilemap extracted by `extract-kill`
maps garbled tile codes to wall/floor without the game's full passability rules.
