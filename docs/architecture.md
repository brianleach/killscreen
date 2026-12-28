# Architecture

```
games/pacman.toml            declarative game definition (set, RAM map, inputs,
        |                    actions, start sequence, reward, done, text layout)
        v
killscreen.game.load_game -> GameDef
        |
        v
killscreen.env.KillscreenEnv  (Gymnasium API)
   |  obs_mode: "pixels" | "pixels+ram" | "maze" | "dkong" | "dkong_wide" | "dkong_levels" | "rivets" |
   |            "elevators" | "conveyors" | "frogger" |
   |            "frogger_ahead" | "qbert" | "jr_jungle" | "jr_chains" | "text"
   |  sticky actions, randomized start delay, frame skip
   v
killscreen.mame.MameBridge  <-- two FIFOs (lockstep) -->  mame/killscreen_bridge.lua
                                                             |
                                                             v
                                                  stock MAME 0.289
                                                  (headless, -nothrottle)

killscreen.vec.make_vector_env   N envs via AsyncVectorEnv (N MAME processes)
killscreen.sim_env.SimPacmanEnv  Pac-Man env backed by the headless Rust engine (no MAME)
   |  sim/core (rules) <- sim/search (rollouts) <- sim/py (PyO3 killscreen_sim)
   |  board JSON, routes and random-directions table are runtime data under gitignored data/
   v
killscreen.sim_planner / sim_planner_rust   route-guided recovery planners
killscreen.sim_fullgame          multi-level planner harness and level chains
killscreen.ppo                   single-file CleanRL-style PPO (env-agnostic)
scripts/train_ppo.py             training + checkpoint + champion/candidate gate
scripts/train_sim_ppo.py         PPO against the simulator
scripts/record_sim_dagger.py     simulator DAgger game recording
scripts/train_sim_dagger.py      simulator DAgger fine-tuning
scripts/check_reward.py          scripted players under a training reward, before training
scripts/save_dkong_starts.py     Donkey Kong: machine states shortly before lost lives
scripts/save_arrivals.py         Donkey Kong: machine states at the start of the rivet screen
scripts/jobs.py                  heavy jobs one at a time, and a list of them
scripts/record_plain.py          Donkey Kong Jr.: games played by hand-written rules, for pretrain.py
scripts/join_nets.py             Donkey Kong and Donkey Kong Jr.: the nets of several screens as one checkpoint
scripts/eval_policy.py           eval a checkpoint or random policy, record mp4 or MAME inputs, headline level-lives counts
scripts/export_teacher.py        PPO champion -> (text state, action) rows
scripts/gameplay_eval.py         LLM plays real Pac-Man through the env
scripts/flywheel_scorer.py       Flywheel eval.metric: command scorer
flywheel/pacman.yaml             Flywheel config for LLM distillation
```

The headless simulator in `sim/` is a separate, clean-room Rust implementation of Pac-Man's
rules for research without MAME. It is validated against MAME traces and planner runs and
uses the same maze observations and PPO checkpoints as the emulator environment. See
[Headless simulator](simulator.md).

The bridge talks to MAME over two named pipes (stock MAME Lua has no sockets):
the Lua script blocks reading the request FIFO, so emulation does not advance
until Python sends a step. That gives exact lockstep, deterministic soft reset
without restarting MAME, arbitrary RAM reads, injected inputs, and raw screen
pixels (rotated upright in Python). `CLAUDE.md` has the full rationale and
verified MAME 0.289 API notes.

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
and peak scores can be lower than with pure determinism. Leave them on for training and for
champion/candidate comparisons, so neither can rely on a single memorized
pattern; the gate's fixed seeds keep it reproducible. Set both to 0 only to
replay one exact game.

## Vectorized throughput (Pac-Man, frame_skip=4, 500 steps, 32-thread host)

| N envs | steps/s | emulated frames/s |
|---:|---:|---:|
| 1 | 1,403 | 5,611 |
| 4 | 3,860 | 15,441 |
| 8 | 5,213 | 20,852 |
| 16 | 6,412 | 25,646 |

Scaling is sublinear because `AsyncVectorEnv` adds about 1 ms per step of
inter-process overhead on top of ~1.3 ms of work per env. N raw MAME bridge
processes without the vector wrapper scale to ~20,000 steps/s at N=16.
