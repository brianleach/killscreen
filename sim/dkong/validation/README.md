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
PYTHONPATH=src .venv/bin/python sim/dkong/validation/replay.py \
  --scene data/sim/dkong/barrel_level1.json \
  --trace data/sim/dkong/trace_net_frame_seed999001.npz \
  --max-frames 2445
```

`replay.py` converts the first recorded RAM row into simulator state (Mario, ten barrel
slots, throw flags, bonus, oil, RNG), injects the recorded RNG state before each frame, and
compares every field in `FIELDS`: score, lives, level, bonus, oil, throw flags, next barrel,
blue threshold, Mario position/motion/jump/ladder state, and status/wild/motion/position/
speed/launch/air/foot/last-girder-y of all ten barrel slots.

## Results (December 28, 2026)

- Stationary trace (`data/sim/dkong/trace_noop.npz`, 700 frames): 700/700 frames match on
  all compared fields, including rolling, ladder descent, wild release and death/respawn.
- Full barrel-screen trace (`data/sim/dkong/trace_net_frame_seed999001.npz`, 2,445 frames
  through the screen clear): 2,445/2,445 frames match on all compared fields, including oil
  lighting, wild bounces, end-of-girder falls, barrel jumps (100 points each), death and
  respawn, and the level-1 clear. `first_divergence` is null and every field rate is 1.0.
- Throughput on the local machine, `frame_skip=4`, noop actions: 4,364 simulator steps/s
  against 807 MAME env steps/s.

## Known gaps

Fireball state and hammer pickup/use on the barrel screen are not modeled or compared yet.
The simulator ends the episode at the screen-clear celebration rather than transitioning to
the next screen. A recorded trace can start at row 0 only; starting mid-trace would need
walk-animation and throw-timer state restored from the trace.
