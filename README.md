<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo.svg" width="480" alt="Killscreen">
  </picture>
</h1>

[![CI](https://github.com/brianleach/killscreen/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/brianleach/killscreen/actions/workflows/ci.yml)

Gymnasium-compatible reinforcement learning environments for golden-age arcade
games (early 1980s), running on stock [MAME](https://www.mamedev.org/) through
its Lua scripting API.

The games: [Pac-Man](docs/games/pac-man.md), [Donkey Kong](docs/games/donkey-kong.md),
[Q*bert](docs/games/qbert.md), [Frogger](docs/games/frogger.md) and
[Donkey Kong Jr.](docs/games/donkey-kong-jr.md) have trained agents.
[BurgerTime](docs/games/burgertime.md),
[Centipede](docs/games/centipede.md) and [Ms. Pac-Man](docs/games/ms-pac-man.md) are set up
to play, with nothing trained on them.

Results at a glance: [brianleach.github.io/killscreen](https://brianleach.github.io/killscreen/),
with a page for each game. The site is plain HTML in `docs/`.

The name comes from the kill screen: the point where the original games break
(level 256 in Pac-Man, level 22 in Donkey Kong). The benchmark question is "how
close does the agent get to the kill screen?"

Each game is described by a small declarative file (MAME set, RAM addresses,
reward spec, done conditions, action set, text layout), so adding a game is
mostly data, not code.

## ROMs: bring your own

Killscreen does **not** include, download, or bundle ROMs, BIOS files, or save
states derived from them. You must supply your own legally obtained ROM sets
and point the project at them:

```sh
export KILLSCREEN_ROM_PATH=/path/to/your/mame/roms
```

The repository `.gitignore` excludes `roms/`, `*.zip`, `states/`,
`checkpoints/`, `data/`, and `runs/` so none of these end up in git.

## Quickstart

Requirements: Linux (primary; macOS should work), [MAME](https://www.mamedev.org/)
0.289 (the Lua API in `mame/killscreen_bridge.lua` is written for 0.289),
[uv](https://docs.astral.sh/uv/), and your own Pac-Man ROM set (`pacman` plus
its parent `puckman`).

```sh
export KILLSCREEN_ROM_PATH=/path/to/your/mame/roms
uv sync                                # env + tests (no torch needed)
uv run pytest                          # tests that need ROMs, MAME or torch skip without them
KILLSCREEN_ROM_PATH=$KILLSCREEN_ROM_PATH uv run python scripts/smoke_random.py
```

CI runs ruff and pytest on every pull request, without ROMs, MAME or torch. There 1,134 tests pass
and 141 are skipped, because they need one of those.

[Training and evaluation](docs/training.md) has the commands to train an agent, test it, record its
games and queue heavy jobs. Training needs PyTorch. The default pin targets AMD Strix Halo (ROCm);
the training page has CUDA and macOS install notes.

## Results

Each agent played its final test once, in live MAME, on games it had never seen, with random delays
and sticky actions on.

| game | test games | games that cleared each level | how it learned |
|---|---:|---|---|
| [Pac-Man](docs/games/pac-man.md) | 100 | level 1: 100, level 2: 95, level 5: 40, level 8: 0 | copied a planner |
| [Donkey Kong](docs/games/donkey-kong.md) | 200 | level 1: 186, level 2: 161, level 3: 66, level 4: 6 | six nets that copied planners, some then trained with PPO |
| [Q*bert](docs/games/qbert.md) | 100 | level 1: 99, level 2: 28, level 3: 0 | copied a planner |
| [Frogger](docs/games/frogger.md) | 100 | levels 1 to 9: 100, level 15: 70 | copied a planner |
| [Donkey Kong Jr.](docs/games/donkey-kong-jr.md) | 100 | level 1: 99, level 2: 82, level 3: 67 | five nets that copied hand-written rules |

- Donkey Kong cleared level 3 in 66 of 200 test games and 62 of 200 fresh practice games, so expect
  about 1 in 3 ([every game](reports/dkong_level3_conv_full_games.json)).
- Frogger games stop once level 15 is cleared, so the test does not say how far that agent can get.
- Donkey Kong Jr. cleared level 3 in 67 of 100 fresh final-test games and 65 of 100 practice games.
  Games stopped there because level 4's springboard has other platform and rope ends and no net yet
  ([every game](reports/dkongjr_level3_full_games.json)).
- On December 28, 2026, the model-based planner in the headless simulator reached Pac-Man's
  level-256 kill screen under sticky actions 0.25, including a full-boot live MAME run (seed
  760201). It is not a learned policy, and full 235-board simulator runs succeeded on 3 of 4
  seeds tried.
- On December 29, 2026, a planner-guided learned policy cleared 98 of 100 level-21 selection
  seeds in our simulator, with 0.52 lives lost. It acts alone at evaluation time. In live MAME
  it does worse: on 100 other seeds it cleared 83 of 100 with 1.42 lives lost, where the
  simulator gave 91 and 0.52 ([how it was measured](docs/games/pac-man.md#the-same-games-in-live-mame)).
- These agents play from values read out of the game's memory, not from the screen. Some of those values
  are things a player cannot see. Each game's page says which.

## How it works

A Lua script inside unmodified MAME waits on a pipe, so no frame runs until Python asks for one. That
keeps the game and the agent in step.

The environment follows the Gymnasium API. Each step sends the inputs, runs the game for a few frames
and returns an observation: the screen, or the screen with memory values. Some games also offer a text
picture of the maze, or a list of numbers such as how far away the nearest ghost is. By default the last
action is repeated instead of the new one a quarter of the time, and each game starts after a short
random delay, so an agent cannot just memorize one sequence.

[Architecture](docs/architecture.md) has a diagram, the reasons for these settings and speed
measurements.

## Headless Pac-Man simulator

`sim/` is a clean-room Rust rules engine for Pac-Man with PyO3 bindings, a CLI and a
Gymnasium environment. It runs without MAME for faster training and planner rollouts, and is
validated against recorded MAME traces, routes and closed-loop planner runs. Real boards,
routes and traces are loaded at runtime from gitignored `data/`; nothing derived from the real
maze is committed. On December 28, 2026, early-turn action buffering let the planner reach
the level-256 kill screen under sticky actions 0.25: 100/100 level-21 clears on seeds
760000-760099 with 0.01 lives lost per board, a full 235-board simulator run on seed 760200,
and a live MAME full-boot run through level 255. See [Headless simulator](docs/simulator.md)
for build steps, runtime data, planners, training scripts and validation results. Proof
recordings are on the [Pac-Man page](docs/pac-man.html#kill-screen) and in
[docs/video](docs/video).

## Adding a new game

1. Find the memory addresses for the score, lives, level and enemies, and check each one against live play.
2. Write them down in `games/<name>.toml` with the inputs, actions and rewards.
3. Add tests, then run `scripts/check_reward.py` before you train.

[Adding a new game](docs/adding-a-game.md) has every step and every option of the game file. If a game
does not fit the format, fix the format instead of special-casing the game.

## Known limitations

- No learned agent has reached a kill screen. Pac-Man's is at level 256; the model-based
  simulator planner reaches it under sticky actions 0.25, but full 235-board runs are not
  guaranteed on every seed and continued play on the level-256 kill screen is not frame-exact.
- The maze view, text view and planner built for Pac-Man only fit Pac-Man and Ms. Pac-Man.
- MAME's Lua API changes between releases. The bridge is checked on 0.289 only.
- Some games play differently from the same seed after a reset.

The full list is in [Known limitations](docs/limitations.md).

## More

- [Headless Pac-Man simulator](docs/simulator.md): clean-room Rust rules engine, planners and
  simulator training.
- [Text observation and LLM distillation](docs/distillation.md): teaching a small language model to play
  Pac-Man.
- [Glossary](docs/glossary.md): plain-language definitions for DAgger, PPO, sticky actions,
  views, gates, and other terms.
- [Gate reports](reports/): comparisons of new agents with the champion.

## License

MIT
