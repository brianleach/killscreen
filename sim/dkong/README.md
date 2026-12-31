# killscreen-dkong-sim

Headless Rust rules engine for research on Donkey Kong, with PyO3 bindings and a CLI. Read
`CLEAN_ROOM.md` first: this tree is an independent clean-room reimplementation, ships no ROM
code or assets, and reads the barrel screen's geometry and the game's motion tables only at
runtime, from the user's own MAME session and ROM.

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

Every scene also needs `tables`: the game's four motion tables. None is in this repository.
`killscreen.dkong_rom.with_tables(scene)` adds them from the `dkong` set in
`KILLSCREEN_ROM_PATH`; `SimDkongEnv`, the playthrough driver and the replay tools call it, so a
scene saved before this still works there. The synthetic scene brings made-up ones.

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
The bonus overflow helper returns 4 at level 22.

Milestone 2 adds the barrel screen: runtime scene extraction from a live MAME session,
rolling barrels with tile-boundary height updates, girder-end drift and bounce physics, wild
barrel bounces, ladder descent decisions, Kong's throw sequence and blue barrel timing, oil
drum lighting, barrel-jump scoring, barrel collision, the recorded death/respawn timeline and
screen clear. The replay harness matches the recorded 700-frame stationary trace and the
2,445-frame full barrel-screen trace (through the screen clear) on every compared field at
every frame: top-level state, Mario state and all ten barrel records. The synthetic scene and
synthetic throw-sequence test run without any real data.

Validation commands and results are in `validation/README.md`. Throughput on the local
machine, `frame_skip=4`, noop actions: 4,364 simulator steps/s against 807 MAME env steps/s.

Milestone 3 adds the rivet screen: the fixed four rivet floors and their two rivet gaps per
floor, five fireball slots (spawn timing, floor and side choice, rolling, slow left movement,
ladder climbs, gap turning, difficulty masks for levels 1-2), two hammers (pickup only on
jump frame 19, swing and 512-frame timer, fireball smash freeze and 300 points), the three
hidden 300-point items at (219, 200), (51, 80) and (147, 240), jump scoring at jump frame 20
for fireballs and Kong's feet, rivet removal and score, gap-fall handling, the measured jump
wall bounce and floor-edge reset, and the rivet-screen death/respawn timeline. The replay
harness matches 45 recorded random frame-level rivet traces plus one item-pickup trace and one
death/respawn trace (47/47, every compared field at every frame). The barrel-screen traces
still match 700/700 and 2,445/2,445 frames.

Not yet modeled on the barrel screen: fireballs and hammers (their state is not in the
compared replay fields yet). On the rivet screen, difficulty 3-5 fireball masks and frozen
fireballs are not validated (the recorded traces reach difficulty 2 only). The simulator
still ends an episode at the screen-clear celebration rather than transitioning into the next
screen.

Milestone 4 adds the conveyor and elevator screens. The conveyor screen models belt
direction and timers, side ladders, pies and the hidden item, fireball spawns and difficulty
masks, marked/frozen fireballs, the one-time extra spawn, clear check and the death/respawn
state resets. The elevator screen models the six lifts, lift timer and riding/landing rules,
spring spawning and arcs, fireballs with marked/frozen ladder behavior, jump bounce resets
off platform and lift undersides, spring/fireball hit boxes, screen clear, and the
death/respawn timeline. The replay harness matches 17 conveyor traces (10 frame traces,
4 full death/respawn traces, 2 level-4/5 noop probes, 1 clear trace) and 19 elevator traces
(16 random frame traces, 2 full death/respawn traces, 1 clear trace) on every compared field
at every frame.

Milestone 5 adds multi-screen progression and the level-22 kill screen. Screen clears now run
the measured clear-celebration stages, add the remaining bonus to the score (including the
7000-point extra life), advance the level/screen pointer and height, and run the measured
step-8/10/11 screen-load and ready timings before starting the next screen's objects at the
spawn point. `Sim::set_scene` swaps the next screen's geometry when the game changes screens.
The bonus timer reload is derived from the starting bonus (`220 - 2 * bonus`, so level 22 is
212), and a barrel-screen bonus timeout counts down 256 frames before the level-22 kill-screen
death and respawn loop. The transition replay harness matches 5 recorded transitions
(barrel level 1 to rivets, barrel level 3 to conveyors, conveyor level 3 to elevators,
elevator level 2 to rivets, rivet level 1 to level 2 barrels) on all progression fields every
frame and on the next screen's objects from step 11 onward. A 900-frame level-22 timeout trace
matches all barrel fields.

Milestone 5 also includes the full-game playthrough driver in
`killscreen.dkong_sim_play`: `Playthrough` drives `PySim` through Donkey Kong's screen
sequence, swapping in the runtime scene for each (screen, level, position), with plain Python
rule/lookahead controllers for the barrel, conveyor, elevator and rivet screens.
`run_playthrough` plays from level 1 screen 1 until game over. One verified run reached level 22
and game over after 254,150 frames and 116 screen transitions, score 722,300: one death on
level 12 rivets and three level-22 bonus-timeout deaths at frames 251808, 252832 and 253856.
This is a rules-engine playthrough by scripted controllers, not a learned-agent result or a
live MAME playthrough. Two things make it easier than the real game: the barrel screens have no
fireballs or hammers at any level, and the controllers look ahead by cloning the simulator,
random numbers included, so they see exactly what will happen. Caveat: the simulator keeps `rng.idle_loops` fixed, and the driver
forces its parity to odd at level 22 or above; with an even byte the barrel throw window closes
at half bonus and the level-22 kill screen would never make its fourth throw or time out. The
real game's idle-loop count changes from frame to frame.
