# killscreen-sim

Headless Rust rules engine for research on Pac-Man, with PyO3 bindings and a CLI. Read
`CLEAN_ROOM.md` first: this crate is an independent clean-room reimplementation, ships no ROM
code or assets, and loads real boards only at runtime from the user's own ROM.

The separate Donkey Kong clean-room simulator lives under `sim/dkong/` with its own workspace,
`CLEAN_ROOM.md` and build instructions.

## Layout

- `core/`: board data, state, Pac-Man and ghost rules, level parameters, `Sim`.
- `search/`: beam/MCTS recovery search using the core.
- `py/`: PyO3 module `killscreen_sim` built with maturin.
- `cli/`: `killscreen-sim` command line tool.
- `validation/`: Python harness that compares the engine against MAME states kept under
  gitignored `data/`, including `generate_sim_routes.py` for building simulator route state
  folders compatible with `killscreen.sim_planner.RouteData`.

## Build and test

```bash
cd sim
cargo test --workspace
cargo run -p killscreen-sim-cli -- --help
cd py && ../../.venv/bin/maturin develop
```

## Board data

`Board` is JSON: `width`, `height`, row-major `tiles` (`wall`, `floor`, `dot`, `energizer`,
`door`, `house`), pixel/tile offsets, Pac-Man and ghost starts, ghost house, tunnel, no-up
tiles and scatter targets. An optional `random_directions` array can hold a runtime-only
frightened-turn candidate table (never committed; synthetic boards may use a small made-up
table). The validation harness builds the board from a live MAME session; tests construct
synthetic boards.

## Python environment

`killscreen.sim_env.SimPacmanEnv` wraps the PyO3 module with the same `maze_turns` observations
and info fields as `KillscreenEnv`, including sticky actions and the Pac-Man start delay. It
loads a board JSON at runtime; the real board stays under gitignored `data/sim/`.

The env is a Gymnasium environment with the same save/load hooks as `KillscreenEnv`:
`save_state(name)` / `load_state(name)` write the simulator state JSON under a session temp
directory, `reset(options={"state": name, "frames": n})` restores a state and advances it,
and practice starts follow the game file's `[practice]` section. `NearDeathStarts` and
`PacmanLives` can wrap it directly; `killscreen.sim_lives.SimPacmanLives` uses the same
DOTS/CLEARED/LOST reward and LIMIT logic and ends an episode when the level clears by
default for the single-level scripts (`end_on_clear=False` continues). The simulator itself
continues through level clear, intermission, death and respawn to the next board.
`killscreen.sim_chain_env.SimChainEnv` wraps a `SimPacmanEnv` for full-game episodes across
levels 2 to 256 with the same reward, flat `levels_cleared` and `lives_lost` info fields,
and an optional `stop_at_level`. `scripts/train_sim_ppo.py` trains PPO with `AsyncVectorEnv`
against the simulator and writes checkpoints compatible with `load_checkpoint` and
`eval_sim_policy`.

`sim/validation/generate_sim_routes.py` replays the runtime per-frame routes L1..L20 and writes
per-level `states.npy`, `keys.npy` and `actions.npy` folders under gitignored
`data/plans/sim_routes/L1..L20` for `SimRoutePlanner` (`route_dir=.../L{level}`, `level=level`).
See `sim/validation/README.md` for commands and validation counts.
