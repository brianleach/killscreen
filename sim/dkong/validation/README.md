# Donkey Kong validation

The harness compares the clean-room simulator with the user's own MAME session. Real scenes,
states and traces stay under gitignored `data/` or a temporary directory; committed tests use
synthetic data only.

## Barrel screen

Build a runtime scene from a live MAME session at the barrel screen (the extractor refuses
to write outside `data/` or a temp directory):

```bash
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src \
  .venv/bin/python sim/dkong/validation/extract_scene.py \
  --out data/sim/dkong/barrel_level1.json
```

The extractor reads the screenshot for girder surfaces and broken-ladder pixel gaps, and
reads the ladder table and state from work RAM. Girder segments are extended one 16-pixel
tile past the drawn ends for barrel movement, as the game does.

Replay a recorded frame-level trace:

```bash
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src \
  .venv/bin/python sim/dkong/validation/replay.py \
  --scene data/sim/dkong/barrel_level1.json \
  --trace data/sim/dkong/trace_net_frame_seed999001.npz \
  --max-frames 2445
```

`replay.py` converts the first recorded RAM row into simulator state (Mario, ten barrel
slots, throw flags, bonus, oil, RNG), injects the recorded RNG state before each frame, and
compares every field in `FIELDS`: score, lives, level, bonus, oil, throw flags, next barrel,
blue threshold, Mario position/motion/jump/ladder state, and status/wild/motion/position/
speed/launch/air/foot/last-girder-y of all ten barrel slots.

## Rivet screen

Replay a frame-level rivet trace:

```bash
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src \
  .venv/bin/python sim/dkong/validation/replay_rivet.py \
  --trace data/sim/dkong/rivet_frames/130002.npz
```

`replay_rivet.py` builds the fixed rivet scene at runtime, converts the first recorded RAM
row into simulator state (Mario, score/lives/bonus, eight rivet flags, five fireballs, two
hammers, difficulty counters, RNG), injects the recorded RNG state before each frame, and
compares score, lives, level, bonus, difficulty/counters, rivets, Mario motion/jump/ladder/
hammer state, hammers, and fireball status/x/y/way/base/wait/frozen/end.

Recorded frame traces live under gitignored `data/sim/dkong/rivet_frames/` (45 random-play
traces from the `rivet0` arrivals) and `data/sim/dkong/rivet_frames_extra/` (one hidden-item
trace and one death/respawn trace). They were made with the MAME bridge on the user's own ROM
set; none are committed.

## Results (December 28, 2026)

- Stationary trace (`data/sim/dkong/trace_noop.npz`, 700 frames): 700/700 frames match on
  all compared fields, including rolling, ladder descent, wild release and death/respawn.
- Full barrel-screen trace (`data/sim/dkong/trace_net_frame_seed999001.npz`, 2,445 frames
  through the screen clear): 2,445/2,445 frames match on all compared fields, including oil
  lighting, wild bounces, end-of-girder falls, barrel jumps (100 points each), death and
  respawn, and the level-1 clear. `first_divergence` is null and every field rate is 1.0.
- Rivet screen: all 45 random frame-level traces (587 to 2,572 frames each) match on every
  compared field at every frame. The hidden-item trace (208 frames) matches the 300-point
  pickup at (147, 240). The death/respawn trace (3,999 frames) matches the rivet death
  subphases, life-state clear and reset, counters, and respawn. Total 47/47 rivet traces,
  `first_divergence` null and every field rate 1.0.
- Conveyor screen: 10 random frame traces (307 to 778 frames), 4 full death/respawn traces
  (1,399 frames each), 2 level-4/5 noop probes (499 frames each) and 1 clear trace (1 frame)
  match on every compared field at every frame. `replay_conveyor.py --trace <path>` runs one.
- Elevator screen: 16 random frame traces (201 to 1,041 frames), 2 full death/respawn traces
  (1,399 frames each, levels 2 and 4) and 1 clear trace (120 frames) match on every compared
  field at every frame. `replay_elevator.py --trace <path>` runs one.
- Screen transitions: 5 recorded clear-to-next-screen traces (barrel level 1 to rivets,
  barrel level 3 to conveyors, conveyor level 3 to elevators, elevator level 2 to rivets,
  rivet level 1 to level 2 barrels) match every progression field at every frame and the next
  screen's object fields from step 11 onward. `replay_transition.py --trace <path>` runs one.
- Kill screen: a 900-frame level-22 bonus-timeout trace matches every barrel field, including
  the 256-frame timeout countdown, the timeout death with the alive flag kept until the clear
  frame, the life loss and the respawn.
- Throughput on the local machine, `frame_skip=4`, noop actions: 4,364 simulator steps/s
  against 807 MAME env steps/s.

## Full playthrough

With a runtime barrel scene under gitignored `data/` or `/tmp`, run the multi-screen driver
from the repository root:

```bash
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src \
  .venv/bin/python sim/dkong/validation/extract_scene.py \
  --out data/sim/dkong/barrel_level1.json

KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src .venv/bin/python - <<'PY'
import json
from killscreen.dkong_sim_play import run_playthrough

print(json.dumps(run_playthrough("data/sim/dkong/barrel_level1.json"), indent=2))
PY
```

The driver builds the other screens' runtime scenes from the validation modules and keeps
all runtime scene data out of the repository. One verified run reached level 22 and game over
after 254,150 frames and 116 screen transitions, score 722,300: one death on level 12 rivets
and three level-22 bonus-timeout deaths at frames 251808, 252832 and 253856. The controllers
are scripted Python rule/lookahead planners, not a learned policy, and this is a simulator
playthrough, not a live MAME playthrough. The barrel screens have no fireballs or hammers in the
simulator, and the controllers look ahead by cloning it, random numbers included, so they see
exactly what will happen. Caveat: the simulator keeps `rng.idle_loops` fixed,
and the driver forces its parity to odd at level 22 or above; with an even byte the barrel
throw window closes at half bonus and the level-22 kill screen would never make its fourth
throw or time out. The real game's idle-loop count changes from frame to frame.

## Known gaps

Fireball state and hammer pickup/use on the barrel screen are not modeled or compared yet.
On the rivet screen, difficulty 3-5 fireball update masks and frozen fireballs at the top of
ladders are not validated (the recorded traces only reach difficulty 2). A recorded trace can
start at row 0 only; starting mid-trace would need walk-animation and throw-timer state
restored from the trace.
