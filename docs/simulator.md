# Headless Pac-Man simulator

`sim/` is a clean-room Rust rules engine for Pac-Man, with PyO3 Python bindings
(`killscreen_sim`) and a command line tool. It runs the game without MAME, so
training and planner rollouts are much faster than the emulator, and it is used
to study recovery and planning on level 21 and later boards.

The simulator is a research tool, not a playable clone. Read
[`sim/CLEAN_ROOM.md`](../sim/CLEAN_ROOM.md) first: it is an independent
reimplementation and ships no ROM code, artwork, audio, real maze data, save
states or input recordings.

**Status, December 28, 2026:** the Pac-Man level-256 kill screen was reached under
sticky actions 0.25 by the planner, validated in live MAME. The kill-screen
milestone is closed; no further training is planned in this repository.

## Clean-room rules

- All Rust code is written fresh, not copied from ROM disassembly or from the
  repository's Python views.
- Real boards, states, traces, routes and the runtime frightened-turn table are
  loaded at runtime from the user's own MAME session. They live under gitignored
  `data/` or a temporary directory and are never committed.
- Committed tests and fixtures use small made-up synthetic boards only.
- The engine is headless: no renderer, audio, sprites, title screen or ROM
  assets.

## Layout

| Path | What it is |
|---|---|
| `sim/core/` | Board data, state, Pac-Man and ghost rules, level parameters, fruit, death and level-clear timing, sprite registers |
| `sim/search/` | Rust rollout search used by the accelerated planner |
| `sim/py/` | PyO3 extension `killscreen_sim` built with maturin |
| `sim/cli/` | `killscreen-sim` command line tool |
| `sim/validation/` | Python harness that compares the engine against MAME, plus trace and route generators |
| `src/killscreen/sim_env.py` | `SimPacmanEnv`, a Gymnasium env with the same maze observations and info fields as `KillscreenEnv` |
| `src/killscreen/sim_lives.py` | `SimPacmanLives`, the near-death reward wrapper for the simulator |
| `src/killscreen/sim_chain_env.py` | `SimChainEnv`, the full-game reward wrapper that continues across cleared levels |
| `src/killscreen/sim_planner.py` | `SimRoutePlanner`, a route-guided recovery planner in Python |
| `src/killscreen/sim_planner_rust.py` | `RustRoutePlanner`, the same planner with candidates scored by the Rust rollout engine |
| `src/killscreen/sim_fullgame.py` | Multi-level planner harness, including level chains |

See [`sim/README.md`](../sim/README.md), [`sim/py/README.md`](../sim/py/README.md)
and [`sim/validation/README.md`](../sim/validation/README.md) for the detailed
APIs and validation commands.

## Build and test

Requirements: Rust (stable), Python 3.12, maturin, and the main Python
environment. From the repository root:

```sh
cargo test --manifest-path sim/Cargo.toml --workspace
cd sim/py && ../../.venv/bin/maturin develop
cd ../..
PYTHONPATH=src .venv/bin/python -m pytest sim/py/tests sim/validation -q
```

The Rust workspace also has a CLI:

```sh
cargo run -p killscreen-sim-cli -- --help
```

CI runs `cargo test --workspace`, builds the Python extension, and then runs the
normal pytest suite. The Python tests that import `killscreen_sim` skip when the
extension is not installed.

## Runtime data

Nothing derived from a real board is committed. The validation harness extracts
what it needs from a live MAME session into gitignored `data/` or `/tmp`:

```sh
# Board JSON from a live level 21 MAME session (needs ROMs and PYTHONPATH=src)
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src .venv/bin/python \
  sim/validation/validate.py extract --out data/sim/board_l21.json

# Level-256 kill-screen tilemap for continued-play validation
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src .venv/bin/python \
  sim/validation/validate_fullgame.py extract-kill --out data/sim/kill_screen_tiles.json

# Per-level route folders for levels 1 to 20 (used by the planner)
PYTHONPATH=src .venv/bin/python sim/validation/generate_sim_routes.py \
  --board data/sim/board_l21.json --routes data/routes \
  --out-root data/plans/sim_routes --random-directions /tmp/rng_cand.npy

# Record per-frame traces from MAME for comparison
KILLSCREEN_ROM_PATH=/path/to/roms PYTHONPATH=src .venv/bin/python \
  sim/validation/record_traces.py route --level L --route data/routes/L21.npy \
  --out data/sim/traces/route_L21.npz
```

The runtime frightened-turn candidate table is required for exact frightened
turns and is never committed. Pass it with `--random-directions`; the
simulator falls back to a deterministic synthetic choice when it is omitted.
For level 21 and above, route folders come from the recorded level-21 route
(`data/plans/routes_frames_plus/L21`); levels 1 to 20 use the generated
`data/plans/sim_routes/L{level}` folders.

## Python environment

`SimPacmanEnv` loads a board JSON at runtime and accepts the same maze
observations (`maze`, `maze_ahead`, `maze_turns`, `maze_turns_actions`,
`maze_turns_actions_history`, `maze_turns_actions_history_buffer`) and info fields as
`KillscreenEnv`. It supports
sticky actions, the randomized start delay, frame skip, practice starts, and the
same `save_state` / `load_state` hooks as the MAME bridge. Simulator states are
JSON files under a session temp directory, never in the repository.

`maze_turns_actions` keeps the 150 `maze_turns` values unchanged and appends 22
action-state values (172 total):

- 5 for the buffered/desired direction (`0` none, `1` up, `2` down, `3` left,
  `4` right), read from the simulator state's `pacman.desired`;
- 5 for the last requested action, one-hot in the same order;
- 5 for the last played action after sticky actions, one-hot in the same order;
- 1 for whether the last requested action was overridden by a sticky action;
- 1 for `pacman.pause_frames / 7` (the pause after a dot or energizer);
- 5 for `pacman.corner_from`, one-hot in the same order (`0` when not
  cornering).

The simulator wrapper adds `pacman_desired`, `pacman_corner_from` and
`pacman_pause_frames` to `last_state`, and resets the requested/played/override
fields at reset or state load. `maze_turns` and its existing checkpoints are
unchanged. Training (`train_sim_rl.py`, `train_sim_ppo.py`) and learned-policy
simulator evaluation (`eval_sim_learned.py`, `sim_eval.py`) accept the new mode
through `SIM_MAZE_VIEWS`.

`maze_turns_actions_history` keeps the 172 `maze_turns_actions` values unchanged
and appends a fixed window of the 6 previous steps, newest first (280 total).
Each step block has 18 values: 5 one-hot requested actions, 5 one-hot played
actions, 5 one-hot desired directions, 1 sticky-override flag, 1 flag for whether
the requested action changed from the step before it, and 1 flag for whether the
played action changed from the step before it. Missing history slots are zeros,
and the changed flags use noop (0) as the value before the first step. The
simulator resets the history on reset, `load_state`, saved-state resets and
practice starts, matching the existing action-state reset. The mode extends the
view prefix chain, so recurrent checkpoints trained on `maze_turns` or
`maze_turns_actions` can resume into it with zero weights for the new columns.
`record_sim_dagger.py --obs-mode` selects the view saved in the row array, and
`train_sim_dagger.py` and `eval_sim_learned.py` take it from checkpoint metadata.

`maze_turns_actions_history_buffer` keeps the 280
`maze_turns_actions_history` values unchanged and appends 20 blocked-direction
early-turn-buffer values (300 total). It has four blocks in the `maze_turns`
direction order (up, down, left, right), five values each: whether that direction
is blocked at Pac-Man's tile; the distance to the next tile where it becomes open
along Pac-Man's current heading, divided by 32 (0 when open or no opening is
found); whether such an opening was found within 32 tiles; whether Pac-Man reaches
that opening alive along the straight path; and the chance to live through turning
into that direction there and the next 24 tiles from that tile, using the existing
best-turn and missed-turn forecast. Open directions keep their block all zeros,
matching the zeros `maze_turns` already gives for blocked directions, and stopped
play gives all zeros. The forecast reuses the existing ghost and turn model: it
advances the ghosts along the straight path to the opening, then plays the 24-tile
forced-turn tree from that opening. That costs an extra forecast for each blocked
direction (usually two) beyond the base view's forecast; the trees are cached per
opening tile and direction, and no live-game timing was measured in this change.
The mode extends the view prefix chain, so checkpoints trained on
`maze_turns_actions_history` or a shorter prefix can resume into it with zero
weights for the new columns. Existing saved `maze_turns_actions_history` rows
cannot be transformed into the new view: recorded simulator rows keep only the
observation vector and eight scalar state fields, not the Pac-Man/ghost positions,
sprites and clocks needed to recompute the forecast. Re-record rows with
`record_sim_dagger.py --obs-mode maze_turns_actions_history_buffer`. Guided learning with
this view reached 98/100 selection clears and 93/100 final-test clears (no saved record of that
test) at level 21 in the simulator with 0.52 and 0.62 lives lost; in live MAME it cleared 83 of 100 other games. See
[Pac-Man](games/pac-man.md#the-same-games-in-live-mame).

A recurrent memory alternative already exists: `killscreen.ppo_recurrent` and
`scripts/train_sim_rl.py` provide a GRU recurrent PPO policy with hidden state
reset at episode boundaries, and `eval_sim_learned.py` resets that hidden state
once per episode through `RecurrentPolicyAdapter`. For planner-copy and DAgger
training a feedforward history window is preferable: each recorded row is a
self-contained Markov observation with a direct action label, so ordinary
actor-critic cross-entropy training and prefix widening from earlier views work
without sequence batching, truncated backpropagation or hidden-state resets
across shuffled rows. Recurrent memory remains the option for longer-horizon RL
fine-tuning if the 6-step window is not enough.

```python
import numpy as np

from killscreen.sim_env import SimPacmanEnv

env = SimPacmanEnv(
    "data/sim/board_l21.json",
    level=21,
    sticky_action_prob=0.25,
    start_delay_max_frames=30,
    obs_mode="maze_turns",
    random_directions=np.load("/tmp/rng_cand.npy"),
)
obs, info = env.reset(seed=720000)
```

`SimPacmanEnv` continues through the level-clear celebration, intermission
timing, death and respawn, and the next board (levels 2 to 256). By default a
single-level episode ends only at game over; `end_on_level_clear=True` keeps
the older stop-at-clear behavior. `SimPacmanLives` also still ends at a cleared
level by default for the existing single-level scripts; pass
`end_on_clear=False` or wrap the env in `SimChainEnv` for full-game episodes.
`SimChainEnv` pays the same DOTS, CLEARED and LOST reward but keeps playing
after a clear, waits through the intermission, and adds flat `levels_cleared`
and `lives_lost` info fields. Both wrappers expose the same maze observations,
sticky actions, start delay, frame skip, practice starts and save/load hooks as
`SimPacmanEnv`.

```python
import numpy as np

from killscreen.sim_env import SimPacmanEnv
from killscreen.sim_chain_env import SimChainEnv

env = SimChainEnv(
    SimPacmanEnv(
        "data/sim/board_l21.json",
        level=1,
        sticky_action_prob=0.25,
        start_delay_max_frames=30,
        obs_mode="maze_turns",
        random_directions=np.load("/tmp/rng_cand.npy"),
    ),
    stop_at_level=256,  # optional: end on reaching the level-256 kill screen
)
obs, info = env.reset(seed=760201)
```

The level-256 tile swap is mirrored into the Python VRAM when the board JSON
contains runtime `kill_screen_tiles`, and saved states carry the board they
were taken with so loading a kill-screen state keeps the same tilemap.
`killscreen.sim_fullgame` remains the route-planner harness that switches
route folders and levels to play chains of boards.

## Planners

`SimRoutePlanner` follows a recorded route as a strong candidate, generates
dot-seeking alternatives, and scores them with Monte Carlo rollouts that model
sticky actions. `RustRoutePlanner` moves candidate scoring into the Rust
rollout engine and adds shared random masks, extra trials for danger states,
endgame rechecks, and optional `--threads` parallel candidate evaluation. Both
planners use early-turn action buffering: when Pac-Man is moving and the path's
next turn direction is blocked until the turn tile, the planner requests that
direction early so a sticky repeat repeats the desired direction instead of
missing the turn. The request is skipped when the current direction is blocked
at a wall, which would freeze Pac-Man. Both take runtime board and route paths.

```sh
PYTHONPATH=src .venv/bin/python -m killscreen.sim_planner \
  --board data/sim/board_l21.json \
  --route-dir data/plans/routes_frames_plus/L21 \
  --seeds 720000-720004 --level 21 --obs-mode maze_turns

PYTHONPATH=src .venv/bin/python -m killscreen.sim_planner_rust \
  --board data/sim/board_l21.json \
  --route-dir data/plans/routes_frames_plus/L21 \
  --seeds 720000-720004 --level 21 --obs-mode maze_turns

PYTHONPATH=src .venv/bin/python -m killscreen.sim_fullgame \
  --board data/sim/board_l21.json \
  --routes-root data/plans/sim_routes \
  --l21-route-dir data/plans/routes_frames_plus/L21 \
  --planner rust --levels 1,2,5,10,15,20,21 --seeds 720000-720004 \
  --workers 5 --random-directions /tmp/rng_cand.npy
```

`sim_fullgame.py` also supports chains with `--chain-start-level` and
`--chain-stop-level`, which keeps one game alive across level transitions.

## Training and evaluation scripts

All scripts take runtime board, route and random-direction paths as arguments;
outputs go under gitignored `runs/` or `data/`.

- `scripts/train_sim_ppo.py`: PPO against `SimPacmanEnv` with near-death starts
  and `SimPacmanLives`. Checkpoints use the same metadata as MAME-trained Pac-Man
  checkpoints and work with `load_checkpoint` and `eval_sim_levels.py`.
  Supports `--levels` with optional `--level-weights` for mixed-level training.
- `scripts/record_sim_dagger.py`: record simulator games with planner labels for
  DAgger or correction training. `--policy-share` sets the share of turns played
  by a policy, `--planner rust` selects the Rust planner, `--obs-mode` selects
  the maze observation saved in the row array, and saved actions are always the
  planner's labels.
- `scripts/train_sim_dagger.py`: fine-tune a policy on recorded DAgger folders.
  `--mask` selects rows by agreement, policy play, or proximity to a lost life;
  `--kl-coef` regularizes toward the base policy. It loads the observation array
  matching the resume checkpoint's `obs_mode` and checks its width against
  `obs_shape`.
- `scripts/eval_sim_levels.py`: evaluate a checkpoint on one or more levels in
  the simulator, reporting clear rate and lives lost.
- `scripts/eval_sim_learned.py`: evaluate a learned checkpoint through
  `SimPacmanEnv` only, with no planner routes or planner actions. Supports
  greedy or sampled play, sticky actions and start delay, per-seed and aggregate
  clears, lives lost, steps, score and dots, plus death, lives-lost,
  level-clear, sticky-override and missed-turn diagnostics. Checkpoints are
  loaded through `killscreen.sim_eval` adapters keyed by `meta["policy_arch"]`;
  existing `ActorCritic` checkpoints use the default `actor_critic` adapter, and
  future recurrent checkpoints can register a loader with
  `register_policy_arch`. Output JSON must stay under gitignored `runs/` or
  `data/` or outside the repository.
- `scripts/eval_mame_levels.py`: older MAME level evaluation for non-recurrent
  checkpoints loaded through `killscreen.ppo`; kept unchanged for existing runs.
- `scripts/eval_mame_learned.py`: MAME level evaluation for learned Pac-Man
  checkpoints, including recurrent PPO checkpoints from `train_sim_rl.py`.
  Loads checkpoints through `killscreen.sim_eval.load_policy_adapter`, resets
  recurrent hidden state once per episode, plays through `KillscreenEnv` with
  the checkpoint's `obs_mode` and `frame_skip`, and uses `PacmanStart` with
  sticky actions and start delay. Supports levels, explicit seeds or seed
  blocks, `--confirm-final-test`, spent-seed rejection, and per-level JSON
  under gitignored `runs/` or `data/` or outside the repository. Episode rows
  carry `seed`, `levels_cleared`, `lives_lost_total`, `steps` and `level`, so
  files compare directly with `compare_sim_mame.py`.
- `scripts/compare_sim_mame.py`: compare simulator and MAME evaluation JSON files
  per seed on cleared, steps and lives lost.

Reserved seed blocks live in `sim/seed_blocks.json`: `diagnostics`
(800000-800099), `selection` (800100-800199) and `final_test` (800200-800299).
`eval_sim_learned.py` and `eval_mame_learned.py` use `diagnostics` by default,
reject spent ranges and require `--confirm-final-test` for the final-test block.
Add new blocks to the manifest instead of reusing spent ranges.

Example live MAME evaluation of a recurrent checkpoint:

```sh
PYTHONPATH=src .venv/bin/python scripts/eval_mame_learned.py \
  --policy checkpoints/pacman_sim_rl_champion.pt --levels 21 \
  --seed-block selection --seed-count 20 --sticky 0.25 --delay 30 \
  --workers 3 --out-dir runs/mame_learned
```

Example mixed-level PPO run:

```sh
PYTHONPATH=src .venv/bin/python scripts/train_sim_ppo.py \
  --board data/sim/board_l21.json --random-directions /tmp/rng_cand.npy \
  --resume checkpoints/pac21_sticky_best.pt --levels 1-20 \
  --sticky-action-prob 0.25 --near-deaths 0.95 --life-loss-ends-return \
  --num-envs 4 --total-timesteps 500000 --out-dir runs/sim_l1_20
```

## Search prototype and batch throughput

The simulator core now stores its immutable `Board` behind an `Arc`, so search nodes clone only
the state. `sim/search/src/batch.rs` adds a rayon-parallel `BatchSim` over one shared board,
and `sim/py` exposes `PyBatchSim` for Python benchmarks and future batched rollouts. The
`sim/py` binding releases the GIL around the Rust work.

`sim/search/src/gumbel.rs` contains the first L21+ search prototype: root sequential halving
with Gumbel noise (not on the published schedule, see below), PUCT below the root, explicit
sticky-action chance branches (requested action versus the previous played action), and an `Evaluator` trait returning five priors and
a value. `PySim.gumbel_action(...)` currently uses a simple built-in heuristic evaluator as a
placeholder; the learned buffer policy and a survival/progress value head are not wired into
the search yet. No route files or early-turn heuristics are used by this search.

Release-build microbenchmark on the local machine, level 21, four frames per step, from
`scripts/bench_sim_search.py`:

- `PyBatchSim` throughput: 1.12M simulator steps/s at one copy, 1.21M at 64 copies and 1.38M
  at 256 copies. The parallel batch path is limited by the board-sharing and per-sim state,
  not by the Python loop.
- Heuristic Gumbel prototype: about 0.01 ms per decision at 8 or 16 simulations and about
  0.03 ms at 32 simulations in this shallow microbenchmark. This measures search mechanics
  only, not the learned evaluator cost.

A first learned spatial prior/value model was trained on 128 teacher plus 128 DAgger grid
games with Rust-computed leaf features (four planes plus 130 scalars covering action state,
sub-tile positions, ghost headings and status, timers and ghost-house counters). It reached
89.6% held-out action accuracy but failed the search stop rule: on seeds 800020-800039 it
cleared 1/20 boards at 0 simulations and 0/20 at 16, 32 and 64 simulations, all with about
3 lives lost. The search formula below the root was wrong in that test.
Corrected on December 31, 2026, it still cleared none of the first 9 games at 32 simulations and
none of the first 6 at 64 (no saved record of this partial rerun), so it stays stopped.
In all of these the root did not follow the
published halving schedule: its first round spends 30 of 32 simulations, or 60 of 64. Details are
in the learned-agent plan.

## Validation

`sim/validation/validate.py` replays recorded routes, frame traces and step
traces against the simulator; `validate_fullgame.py` replays the deterministic
route through the kill screen and can extract the runtime level-256
`kill_screen_tiles` tilemap from MAME; `validate_planner_mame.py` runs the Rust
planner closed-loop against live MAME and reports per-level state match rates.
Results from the December 27 to 28 validation runs:

- Full-game deterministic route: reaches level 256 (raw 255, kill screen live),
  0 deaths, 4 lives, score 668,800, matching MAME on all compared fields.
- All 21 route traces (levels 1 to 21), fruit, death and random traces match
  100% on all 43 fields. All 21 level-21 policy traces match 100%; 100/100
  level-21 policy seeds match MAME on clears, steps and score, and 30 lower-level
  policy seeds match per seed with the runtime frightened-turn table.
- Closed-loop Rust planner against MAME before early-turn buffering: 35/35
  clears across levels 1, 2, 5, 10, 15, 20 and 21. A chain from level 20 through
  22 matched 17,778/17,778 states. A chain from level 1 through 10 cleared 20/20
  levels in two seeds with mismatches only in intermission substates.
- Early-turn buffering results, December 28, 2026, at level 21, sticky actions
  0.25, start delay 0-30, seeds 760000-760099: default adaptive planner cleared
  100/100 boards with 99 zero-death clears, 0.01 lives lost per board and mean
  822 steps; common-random + always-24 trials cleared 100/100 with zero deaths
  and mean 841 steps. Full 235-board simulator runs from level 21: seed 760200
  reached level 256 with 1 death, 3 lives left and score 656,000; seed 760203
  reached level 256 with 2 deaths; seed 760202 failed at level 216 after 3 lives
  lost. Full boot seed 760201 reached level 256 with 3 deaths, 1 life left and
  score 699,500.
- Live MAME, level 21, seeds 720000-720004 with fixed early-turn: 5/5 zero-death
  clears, mean 816.6 steps, 4,088/4,088 decoded states exact. Live MAME chain
  levels 21-255 seed 760200 cleared all 235 boards and reached level 256 with 1
  death and score 656,000; 201,296/201,297 states matched, the mismatch at step
  31 of the level-256 kill screen. Live MAME full boot seed 760201 with
  `kill_screen_tiles` and `--continue-on-mismatch` cleared levels 1-255 with live
  play exact outside intermission substates 32-36, matched score 699,500 and 1
  life at level 256, then diverged after 30 states of continued kill-screen play.
- Learned policy at level 21 remains 35/100 clears with 2.61 lives lost. DAgger
  rounds and fine-tunes did not reliably improve it; a 500k PPO run reached 24/80
  simulator clears against 18/80 for the base and 8/20 MAME clears against 5/20 on
  seeds 738010-738029, but the fresh simulator block was flat and the MAME
  difference is within noise.

Remaining gaps: intermission cutscene actor positions and timers are not
frame-exact (live play and level transitions match); continued play on the
level-256 kill screen diverges from MAME after its first 30 states, likely
because the runtime tilemap maps garbled tile codes to wall/floor without the
game's full passability rules; MAME continues attract-mode animation after game
over while the simulator stops at the final game state; and exact frightened
turns need the runtime candidate table.
