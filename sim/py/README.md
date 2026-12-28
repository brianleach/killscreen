# killscreen_sim (Python bindings)

PyO3 bindings for the clean-room Pac-Man rules engine in `sim/core` and `sim/search`.
Real boards are loaded at runtime from the user's own MAME session; committed tests use
small synthetic boards only (see `../CLEAN_ROOM.md`).

## Build

```bash
cd sim/py
/Users/brian.leach/code/killscreen/.venv/bin/maturin develop
```

`maturin develop` installs the module into the active virtualenv (use the main
`/Users/brian.leach/code/killscreen/.venv`). `maturin build` produces a wheel without
installing it.

## API

```python
import json
import killscreen_sim

sim = killscreen_sim.PySim(board_json, level)
```

- `PySim(board_json: str, level: int)` builds a fresh game at display level `1..=256`.
  `board_json` is the `Board` JSON described in `../README.md`. Raises `ValueError` on a
  malformed board or a tile count that does not match `width * height`.
- `PySim.from_json(board_json: str, state_json: str) -> PySim` restores a sim from a board
  and a state produced by `state_json()` (or the CLI). Raises `ValueError` on bad input.
- `sim.clone() -> PySim` returns an independent copy; `copy.copy(sim)` does the same.
- `sim.board_json() -> str` returns the board JSON.
- `sim.state_json() -> str` returns the current state as JSON.
- `sim.state() -> dict` returns the current state as a Python dict with the same fields as
  `state_json()` (`frame`, `level`, `score`, `lives`, `dots_eaten`, `dots_remaining`,
  `pacman`, `ghosts`, `mode_timer`, `energizer_timer`, `ghosts_eaten`, `phase`, `release`,
  `done`).
- `sim.step(action: int, frames: int) -> str` holds `action` (`0` noop, `1` up, `2` down,
  `3` left, `4` right) for `frames` frames and returns the step result as JSON:
  `{"events": [...], "done": bool}`. Raises `ValueError` if `action` is not `0..=4`.
- `sim.plan(horizon_frames: int, beam_width: int, action_frames: int) -> str` returns the
  planned action bytes as a JSON list.
- `sim.evaluate_paths(candidates: list[list[int]], config_json: str | None = None) -> dict`
  evaluates tile-path candidates from the current state in Rust. `candidates` are tile
  indices (`row * width + col`); each path is followed tile by tile. `config_json` overrides
  `RolloutConfig` fields such as `steps`, `action_frames`, `sticky_prob`, `trials`, `seed`,
  `common_random`, `last_action`, `death_penalty`, `death_step_bonus`, `clear_bonus`,
  `dot_weight`, `dot_decay_steps`, `progress_weight`, `progress_cap`, `danger_weight`,
  `stop_at_end` and `risk_weight`. Returns `{"scores": [...], "best": index}` where each
  score has `mean`, `min`, `max`, `death_rate`, `clear_rate`, `mean_dots`, `mean_steps` and
  per-trial `outcomes`.
- `sim.evaluate_actions(candidates: list[list[int]], config_json: str | None = None) -> dict`
  does the same for held-action sequences (one action per decision step).
- `sim.rollout_path(path, config_json=None) -> dict` and
  `sim.rollout_actions(actions, config_json=None) -> dict` run a single deterministic rollout
  with an explicit sticky mask seed and return `value`, `died`, `cleared`, `steps`, `dots`,
  `score_gain`, `end_distance` and `death_step`.
- `PyRolloutEngine(board_json: str)` holds a board and exposes the same
  `evaluate_paths`, `evaluate_actions`, `rollout_path` and `rollout_actions` methods taking a
  `state_json` argument, plus `board_json()`.

`level` in the state is the raw 0-based game level; the displayed level is `level + 1`.

## Tests

With the module built into the main venv:

```bash
/Users/brian.leach/code/killscreen/.venv/bin/python -m pytest sim/py/tests
```

The tests build a tiny synthetic board in code and check construction, JSON round-trips,
`state()`, `clone()`, `step()` and `plan()`. No real maze data is stored.
