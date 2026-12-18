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

See `CLAUDE.md` for conventions, transport rationale, and MAME API notes.

## License

MIT
