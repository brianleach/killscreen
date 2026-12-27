# Validation

Clean-room validation compares `killscreen_sim` with states recorded from the user's own MAME
session. Real boards, states and traces stay under gitignored `data/` or a temporary directory;
committed tests use synthetic boards only.

The harness to build here:

- Build a board JSON at runtime from a live MAME env's tilemap and the game definition (never
  commit the real board).
- Replay a recorded route or planner trace one frame at a time and compare Pac-Man and ghost
  positions, dots, lives and score against the recorded states.
- Report match rates and the first divergence.
- Keep a synthetic smoke test that needs no ROM.
