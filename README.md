# Killscreen

Gymnasium-compatible reinforcement learning environments for golden-age arcade
games (early 1980s), running on stock [MAME](https://www.mamedev.org/) through
its Lua scripting API.

The name comes from the kill screen: the point where the original games break
(level 256 in Pac-Man, level 22 in Donkey Kong). The benchmark question is "how
close does the agent get to the kill screen?"

Each game is described by a small declarative file (RAM addresses, reward spec,
done conditions, action set), so adding a game is mostly data, not code.

## ROMs: bring your own

Killscreen does **not** include, download, or bundle ROMs, BIOS files, or save
states derived from them. You must supply your own legally obtained ROM sets
and point the project at them:

```sh
export KILLSCREEN_ROM_PATH=/path/to/your/mame/roms
```

The repository `.gitignore` excludes `roms/`, `*.zip`, `states/`,
`checkpoints/`, `data/`, and `runs/` so none of these end up in git.

## Status

- Milestone 0: scaffold.
- Milestone 1: MAME bridge. `mame/killscreen_bridge.lua` + `killscreen.mame.MameBridge`
  run stock MAME 0.289 headless and unthrottled in lockstep over two FIFOs:
  step N frames with injected inputs, read arbitrary RAM, return the screen
  pixels, and soft-reset deterministically. Random-agent smoke test
  (`scripts/smoke_random.py`) runs 1,000 steps at ~2,200 steps/s.
- Milestone 2: game definition format. `games/pacman.toml` holds the MAME set,
  start sequence, inputs, action set, RAM map (score, lives, level, dots,
  Pac-Man and ghost positions/states, energizer timer, death flag, game
  state), reward weights, and done conditions. `killscreen.game.load_game`
  validates the file; `killscreen.reward.compute_reward` computes rewards from
  RAM deltas. Every Pac-Man address was verified empirically against MAME
  0.289 during live play (two full bot games) and cross-checked against the
  published engine disassembly notes.
- Milestone 3: Gymnasium environment. `killscreen.env.KillscreenEnv` built from
  a game definition, passing Gymnasium's env checker. Default observation is
  grayscale, downscaled to 84x84, frame-stacked 4 deep (`uint8`), with
  `obs_mode="pixels+ram"` adding a normalized RAM feature vector. Frame skip,
  sticky actions, and randomized start delay are configurable. The vectorized
  version (`killscreen.vec.make_vector_env`) runs N headless MAME processes in
  parallel through `gymnasium.vector.AsyncVectorEnv`.

### Vectorized throughput (Pac-Man, frame_skip=4, 500 steps, 32-thread host)

| N envs | steps/s | emulated frames/s |
|---:|---:|---:|
| 1 | 1,403 | 5,611 |
| 4 | 3,860 | 15,441 |
| 8 | 5,213 | 20,852 |
| 16 | 6,412 | 25,646 |

Scaling is sublinear because `AsyncVectorEnv` adds about 1 ms per step of
inter-process overhead on top of ~1.3 ms of work per env. N raw MAME bridge
processes without the vector wrapper scale to ~20,000 steps/s at N=16.

## Determinism, sticky actions, and start delays

Arcade Pac-Man's ghosts are deterministic given the same inputs, so an agent
could memorize one fixed action sequence (a "pattern") instead of learning to
react to the ghosts. To make that harder, the environment defaults to:

- **Sticky actions** (`sticky_action_prob=0.25`): with 25% probability the
  previous action is repeated instead of the chosen one, the same idea Atari's
  Arcade Learning Environment uses. The policy has to stay robust when an
  intended move lands a frame late.
- **Randomized start delay** (`start_delay_max_frames=30`): after the READY
  screen the game runs 0-30 extra no-op frames before control starts, shifting
  the ghost schedule relative to the agent's first move. It is drawn from the
  Gymnasium RNG, so `reset(seed=...)` remains reproducible.

Tradeoff: these options add noise, so the learning curve is slightly noisier
and peak scores can be lower than with pure determinism. For evaluation and
champion/candidate comparisons, set both to 0 (or to fixed values) so runs are
exactly reproducible; for training, leave them on so the policy cannot rely on
a single memorized pattern.

See `CLAUDE.md` for conventions, transport rationale, and MAME API notes.

## License

MIT
