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

Milestone 0: scaffold. See `CLAUDE.md` for conventions and the roadmap.

## License

MIT
