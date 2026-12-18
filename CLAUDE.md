# Killscreen

Gymnasium-compatible RL environments for golden-age arcade games, running on
stock MAME through its Lua scripting API. Each game is described by a small
declarative file (RAM addresses, reward spec, done conditions, action set);
adding a game is mostly data, not code.

## Ground rules

- Never download, bundle, or commit ROMs, BIOS files, or save states derived
  from them. ROMs are bring-your-own. The ROM directory comes from the
  `KILLSCREEN_ROM_PATH` env var (local value: `/workspace/games/retropie/roms/arcade`).
- Never stub or fake the emulator. If MAME or the ROM path is missing, stop and
  report what to install or set.
- Stock MAME only. Do not fork or patch the emulator; if we hit a wall, stop and
  explain why before proceeding.
- Before writing or changing any Lua, check `mame -version` and read the Lua API
  docs for that exact version at docs.mamedev.org. The API changes across
  releases (frame callbacks especially). Do not write Lua from memory.
- Be honest in reports: if something does not work or a number is poor, say so.
  No placeholder results.
- Commit at every milestone; never leave a milestone uncommitted.

## Stack

- Python 3.12+, managed with uv
- Gymnasium for the env API
- PyTorch for training (single-file CleanRL-style PPO)
- pytest for tests, ruff for lint
- Primary target: Linux (Arch, torch on ROCm). macOS nice-to-have.
- License: MIT

### Torch on this machine

Do not install PyPI torch on the Framework Desktop: the PyPI ROCm wheels hard-freeze
this box. Torch must come from AMD's gfx1151 index. Install it explicitly, not
through a plain `uv sync` that resolves torch from PyPI.

## Conventions

- `games/*.toml` are pure data. If a new game needs a code change, fix the
  format or the core instead of special-casing the game.
- Keep the training entrypoint decoupled from the env package so external
  pipelines (Flywheel, scripts) can drive the env.
- Tests where cheap: game definition loader, reward computation, env API
  contract, Flywheel scorer contract.
- MAME transport: TODO (decided in milestone 1, justified here).

## Layout

- `src/killscreen/` - Python package (MAME bridge, game loader, env, training)
- `games/` - per-game TOML definitions
- `tests/` - pytest suite
- `mame/` - Lua scripts loaded by MAME at startup
