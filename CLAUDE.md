# Killscreen

Gymnasium-compatible RL environments for golden-age arcade games, running on
stock MAME through its Lua scripting API. Each game is described by a small
declarative file (RAM addresses, reward spec, done conditions, action set);
adding a game is mostly data, not code.

## Ground rules

- Never download, bundle, or commit ROMs, BIOS files, or save states derived
  from them. ROMs are bring-your-own. The ROM directory comes from the
  `KILLSCREEN_ROM_PATH` env var.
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
## MAME bridge (milestone 1, verified on MAME 0.289)

Transport: two named pipes (FIFOs), one for requests and one for responses,
created per session in a temp dir. Stock MAME's Lua has `io.open` but no
sockets; a FIFO pair is the simplest reliable lockstep channel. The Lua script
blocks on `req:read("*l")` between commands, which freezes emulation, so frames
only advance when Python sends `STEP`. Replies are a text header line plus raw
32-bit screen pixels. Python opens both FIFOs `O_RDWR` so neither side blocks
on open and reads time out instead of hanging on EOF.

Launch: `mame <set> -rompath $KILLSCREEN_ROM_PATH -video none -sound none
-samplerate 1000 -nothrottle -skip_gameinfo -frameskip 0 -noplugins -autoboot_script
mame/killscreen_bridge.lua -autoboot_delay 1` with `SDL_VIDEODRIVER=dummy` and
`SDL_AUDIODRIVER=dummy`. Bridge config (FIFO paths, input field map) is written
to a temp Lua file and passed via `KILLSCREEN_BRIDGE_CONFIG`.

MAME mixes sound even with `-sound none`, so `-samplerate 1000` saves time. RAM states
match the default rate over 1,011 Donkey Kong and 1,646 Pac-Man steps. With the
`dkong` view also no longer fetching the screen, a Donkey Kong env step went from about
3.8 to 1.7 ms; a Pac-Man `maze` step barely changed (1.20 to 1.16 ms).

The bridge sets `OSDPROCESSORS=1` for MAME unless it is already set. Without it Donkey Kong
gets three worker threads that make it no faster: 2,000 steps of 4 frames took 5.7 CPU
seconds without and 3.0 with it, at 525 and 616 steps/s (mean of 4 runs each on a busy
machine). Pac-Man and Q*bert get no worker threads, so it changes nothing for them. Over
1,500 steps Pac-Man's decoded state was the same either way.

`[[blank_roms]]` in a game file (`set`, `file`, `size`) names device ROMs that nobody
supplies. The bridge writes that many zero bytes to its session temp folder and adds the
folder to the end of `-rompath`, so a real file in the user's folder wins. Use it only for
chips the game's program does not depend on, such as speech.

Verified API details (0.289):
- `emu.wait_next_frame()` works inside the `-autoboot_script` coroutine.
- `screen:pixels()` returns a binary string of 32-bit 0xAARRGGBB pixels in
  native orientation (Pac-Man: 288x224, `screen:orientation()` rotation 90;
  rotate 90 degrees clockwise for the upright vertical monitor).
- `machine:soft_reset()` re-runs the autoboot script (it runs from the machine
  reset callback), so the bridge hands off to the restarted instance, which
  settles `reset_frames` frames and sends `READY` again. Reset is deterministic.
- Inputs: `port.fields[name]:set_value(1)` / `clear_value()`. Pac-Man's IN0
  (coin + joystick) is not polled by the game until its attract loop reaches
  the input check, a few hundred frames after boot; wait before coining up.
- RAM: `devices[":maincpu"].spaces["program"]:read_u8/u16/u32(addr)`. Pac-Man
  work RAM starts at 0x4C00 (0x0000-0x3FFF is ROM).

## Environment conventions (milestone 3)

- `KillscreenEnv` observation: rotated upright (per `screen_rotation`), grayscale
  luma, area-averaged downscale to `obs_size` (default 84x84), stacked
  channel-first `(stack_frames, H, W)` uint8. `obs_mode="pixels+ram"` returns a
  Dict with `pixels` plus `ram` float32 features normalized to [0, 1] by each
  field's max representable value.
- `obs_mode="maze"` returns a float32 vector from `killscreen.features.MazeView`
  (corridor distances to dots and ghosts; 108 values for Pac-Man) and reads the screen
  only when `render_mode` is set. The view is built from the tilemap at the first reset
  and infers headings from movement, which a reset, a lost life or a new level clears.
  Checkpoints and recorded examples depend on the meaning and order of its values. After
  changing either, recompute the examples from their saved states and train again.
- `killscreen.eval.run_episode` records `lives_by_level` (lives when each display level
  starts) and `lives_lost_by_level`. `summarize` and `scripts/eval_policy.py` report
  `level1_clears`, `two_plus_lives`, `clean_level1` and `level2_clears`, plus `mean_level1_dots`
  from `dots_by_level`. It also records `max_height` (excluding jumps), `ladder_steps`
  and `screens_cleared` from `env.last_state` for Donkey Kong. `eval_policy.py
  --workers N` evaluates a checkpoint's seeds in parallel; use `--sticky-action-prob
  0.25 --start-delay-max-frames 30 --max-steps 30000` for the 100-game Pac-Man tests.
- `downscale="nearest"` is only for checkpoints trained before the setting
  existed (`load_checkpoint` fills it in). It drops 180 of Pac-Man's 244 dots
  from the 84x84 view, so use it only to run or resume those checkpoints.
- `info` holds flat scalar metrics only (`score`, `level`, `lives`,
  `dots_eaten`, `dots_remaining`, `ghosts_eaten`, `game_state`,
  `level_substate`). Do not put nested dicts in `info`: gymnasium's vector env
  batching rebuilds arrays per key and costs ~0.5 ms/step. Full decoded RAM
  state is available as `env.last_state`.
- Determinism controls default on: `sticky_action_prob=0.25` and
  `start_delay_max_frames=30` (drawn from `self.np_random` in `reset`). Set
  both to 0 only to replay one exact game.
- MAME nvram/cfg/state/snapshot dirs are isolated per session in the temp dir
  so parallel instances cannot race or persist state.
- Vector env: `make_vector_env(game, n, **kwargs)` wraps
  `gymnasium.vector.AsyncVectorEnv` with `partial(KillscreenEnv, ...)` (game
  must be a path/name, not a GameDef). Measured on this host (32 threads,
  frame_skip=4): N=1 1403, N=4 3860, N=8 5213, N=16 6412 steps/s. Raw bridge
  processes reach ~20k steps/s at N=16; AsyncVectorEnv IPC (~1 ms/step) is the
  limit. Threads are worse (GIL).

## Bridge protocol v2 (milestone 6)

- `STEP <action> <frames> <reads|-> <range addr:len|- > <pixels 0|1>`; reply
  header `OK <vals|-> <w> <h> <rangehex|->` then w*h*4 bytes of pixels when
  pixels=1. `MameBridge.step(action, frames, reads=None, *, range_read=None,
  pixels=True)` returns `(values, pixels|None, range_bytes|None)`.
- Text observation: `obs_mode="text"` returns a prompt rendered by
  `killscreen.text.action_prompt(game, state, vram)`. The `[text]` section of
  the game TOML holds the VRAM tilemap layout, glyphs, tile offsets, and
  `extra_empty_tiles` (Pac-Man ghost-house interior tiles 0xFC/0xFD).
  `include_vram=True` on pixel envs fetches `env.last_vram` too (used by the
  exporter).
- Pac-Man VRAM at 0x4040: 28 columns x 32 rows column-major (col*32 + row);
  rows 1..31 are the 31-row maze; 0x10 dot, 0x14 energizer, 0x40 floor, 0xFC/
  0xFD house interior, other values wall tiles. Tile col = (pixel_x >> 3) - 2,
  row = (pixel_y >> 3) - 1 into the 31-row grid.

- Save states: `machine:save` / `machine:load` (0.289) only schedule the work.
  `SAVE <path>` is taken at the start of the next `STEP`, so it adds no frames.
  Another save or a load cancels a save still waiting, and one caught by a reset
  loads back as a machine that resets again, so `MameBridge` steps one frame
  before any of the three.
  `LOAD <path>` advances until `emu.add_machine_post_load_notifier` fires. State
  files stay in the session temp dir and are deleted on close (`keep_state` copies one out,
  `add_state` makes one loadable); never commit them.

- Recordings: `killscreen.recordings` runs `-playback` through the bridge and reads
  the player's inputs with `HELD`. Recordings from WolfMAME 0.177 and later replay
  exactly on 0.289; three from 0.157 and earlier do not. Pac-Man's score counter
  wraps at 1,000,000. Recordings and the examples made from them stay in `data/`
  (gitignored); never commit them. A row's action is read over the 4 frames after
  its frame (an input shows in `HELD` one frame after it is set). Each example
  folder holds the `downscale` it was made with, and `pretrain.py` writes that
  into the checkpoint.

- `[reward].dot_distance_scale`: `killscreen.maze` walks the VRAM tilemap from
  Pac-Man to the nearest dot. Steps that eat a dot or jump more than two tiles (a
  respawn) are not paid. Reading VRAM costs about 20% of a single env's speed.

- `killscreen.planner` needs the tilemap (`include_vram=True` or `obs_mode="maze"`)
  and plans with `save_state` / `load_state` on the env's own bridge. A load runs one frame with whatever input was
  last held, so the planner holds the env's last action before every load, and the game
  resumes a frame after the observation the plan was made for. It tracks tiles, where
  "left" is column + 1. It plays about 4 env steps/s per process.
- `plan_games.py` writes `{maze,actions,scores,states,keys}.npy` per game to
  `data/plans` (gitignored); never commit them. `import_recordings.py` still writes
  frames and RAM; `pretrain.py` reads either layout, one per run, and saves a maze or a
  `pixels+ram` checkpoint to match. The saved action is the planner's, not the one a
  sticky action or `--policy` played, and `scores` is NaN except on planned steps.
  `--policy` takes only checkpoints that play from the view being recorded. Keep its
  seeds apart from the test seeds: 10000-10019, 30000-30099 and 70000-70099, and from
  90000-90099, which picks checkpoints.

## Training and gate conventions (milestone 4)

- Practice starts: `train_ppo.py --practice-prob P` starts that share of training
  episodes from states each env saved when `[practice].field` dropped to a
  `save_at` value (last 40 kept per env). Evaluation never uses them. Episode
  records carry `practice_start`, and the printed averages skip those episodes.
- `--life-loss-ends-return` cuts returns at each lost life in the learner only;
  episodes, records and evaluation still run to game over.

- `killscreen/ppo.py` imports only gymnasium/torch/numpy (no env package); it
  takes any vector env factory. `scripts/train_ppo.py` wires it to Killscreen.
- `--resume <checkpoint>` initializes weights from a checkpoint (model only,
  no optimizer state; lr annealing restarts).
- Champion gate: `reports/<run>_gate_step<N>.md`; champion is
  `checkpoints/<game>_champion.pt`; rule in `killscreen.eval.compare_summaries`:
  highest level, then screens cleared (always 0 for Pac-Man), then score, then dots, then
  ghosts; ties keep the champion.
  Evaluation is greedy, sticky 0.25, start delay 0-30, seeds 10000-10019.
  Reports up to `dkong_shaped` used sticky 0 and delay 0, so each Pac-Man one
  compares two single games.
- Torch lives in the `train` group, pinned to AMD's gfx1151 index (rocm7.13
  cp312 build). Do not switch it to PyPI ROCm wheels on this box.
- Known result: the best agent uses the maze view, copied the planner and had three
  correction rounds (`checkpoints/teach/maze3.pt`, also copied to
  `checkpoints/pacman_best_maze.pt`). On seeds 70000-70099 it reaches level 2 with two
  or more lives in 63 of 100 games and clears level 2 in 38. PPO from it (lr 5e-5, the
  checkpoint the practice seeds picked, 2.0M of 5M steps) got 47; the 4.5M checkpoint
  got 53. The second PPO run (10M steps, practice starts) missed its bar: best
  checkpoint `checkpoints/ppo_maze_practice/step_9996288.pt` (copied to
  `checkpoints/pacman_best_rl.pt`) got 70/100 on practice seeds, 64/100 on 70000-70099
  and 70/100 on 30000-30099, with 32 level 2 clears and 6,495 score on 70000. The
  gate promoted `step_7010304.pt` at 7M into `checkpoints/pacman_clear_champion.pt`;
  the old screen champion was backed up as `pacman_clear_champion_screen.pt`. Resume at
  lr 5e-5 or less; 2.5e-4 set the policy back.
- Correction rounds: 112 games per round with seeds 231000-231111, 232000-232111,
  233000-233111, 234000-234111; `plan_games.py --policy-share 0.8 --max-steps 6000`,
  then `pretrain.py` on all games so far (holdout first_100003 s0_200000 s0_200001 plus
  four from the new round), `--updates 30000 --batch 1024 --learning-rate 1e-3
  --weight-decay 0.01`. Round 3 is the kept checkpoint; round 4 did not improve the
  practice-seed result. `data/pacman_near.toml` has `name = "pacman_clear"`, so
  `train_ppo.py` gates against `checkpoints/pacman_clear_champion.pt`; copy `maze3`
  there (after backing up the old champion) before an RL run so the gate compares
  against it.
- Second PPO run (December 21): resume `maze3`, `--practice-prob 0.75`, 10M steps,
  lr 5e-5, same `data/pacman_near.toml` reward. Bar set beforehand: 75/100 on seeds
  90000-90099 and 70/100 on 70000-70099. Run name `ppo_maze_practice`; best checkpoint
  `step_9996288.pt` (70/64/70 two+ on practice/70000/30000). Missed both bars.
- Pac-Man training is paused after the last RL attempt. Train one run at a time. On the
  CPU (GPU hidden) PPO runs at ~600 steps/s from pixels (`OMP_NUM_THREADS=14`) and
  ~2,700 from the maze view.

## LLM distillation / Flywheel (milestone 6)

- `scripts/export_teacher.py` -> `data/pacman_distill/{train,eval}.jsonl`
  (Flywheel `messages` rows; eval rows carry `meta.teacher_action`).
- `flywheel/pacman.yaml` with `root: data/flywheel` so all Flywheel state
  stays under gitignored `data/`. Run the Flywheel CLI from a checkout (we
  used a read-only clone in scratchpad); set `FLYWHEEL_PYTHON=~/venvs/lora-rocm72/bin/python`.
  Before a Flywheel ROCm training run: `ollama stop` loaded models and
  `powerprofilesctl set balanced`.
- Scorer: `scripts/flywheel_scorer.py` (1.0 = parsed action matches teacher).
  `scripts/gameplay_eval.py` runs the adapter through `KillscreenEnv` text mode.
- Do not modify the Flywheel repo; proposals go in `docs/flywheel-proposal.md`.

## Second game: Donkey Kong (milestone 7)

- `games/dkong.toml`: RAM map from the Donkey Kong reverse-engineering
  notes, verified through the bridge. Screen rotation 270, ready delay 1020 frames after start press,
  step 0x0C = playing, 0x0D = dying, done when lives (0x6228) == 0. Score is
  0x60B2 (3-byte BCD little-endian). Format additions: `[[ram_records]]`,
  `[reward].potential_field/potential_scale`, `[game].level_offset` (1 for
  Pac-Man, 0 for DK). `info["level_display"]` = level + level_offset; use it
  for highest-level metrics.
- Unshaped baseline definition lives at `data/dkong_unshaped.toml` (score
  only: potential_scale 0, no death/level bonuses), gitignored, regenerated
  from `games/dkong.toml` by zeroing the reward extras.
- `obs_mode="dkong"` (`killscreen.features.DkongView`, 111 values) describes the barrel
  screen from RAM: Mario's girder, state and speed, the full ladder he goes to next and
  the way left to the top (geometry in `killscreen.dkong_route`), then the nearest
  barrels on his level, on the girder above, over that ladder and over him, the nearest
  barrels of all and the nearest fireballs. Speeds come from the step before, which a
  reset, a lost life or a new screen clears. It does not know the other screens.
  Checkpoints depend on the meaning and order of its values.
- Known result: `checkpoints/dkong_route/ppo1/step_05996544.pt` (copied to
  `checkpoints/dkong_champion.pt`) clears the first screen in 79 of 100 games on seeds
  70000-70099 (59 with two or more lives, 37 clean; mark set beforehand: 60) and 245 of 300
  on 91000-91299, which picked it. Both with `--workers 24`. It is PPO from
  `checkpoints/dkong_route/copy.pt`, which copied 160 planner games (120000-120159) and
  three correction rounds (241000-241111, 242000-242111, 243000-243111). An average
  of five nets, and a planner that cannot see `$6018`, did not improve the copy.
  Set `OMP_NUM_THREADS` for training on the CPU: without it one run was over ten times slower.
- The view before it was a raw RAM dump of 160 values. Checkpoints trained on it
  (`dkong_view`, `dkong_teach_ppo`, `teach/dkong_view.pt`) no longer play in the env (the first action
  fails on the shape) or pass `--resume`, and the `dkong.npy` files recorded with it are ignored: `pretrain.py` works
  the view out from `states.npy`. `train_ppo.py` stops at the start if
  `dkong_champion.pt` is one of them; move it away first.
- `train_ppo.py --barrel-screen` wraps each training env in
  `killscreen.dkong_route.BarrelScreen`: the reward is progress along the route / 60, -5
  for a lost life and +10 for the clear, which ends the episode. The gate still plays
  full games. `--resume-logit-scale` multiplies the resumed actor's last layer, so that
  sampled play starts nearer the greedy play that was copied. The settings used are in
  the README.
- `pretrain.py` on Donkey Kong games without frames trains for the barrel screen alone:
  it uses only rows where Mario is in play there, copies the recorded action (not the
  planner's scores, so `--score-temperature` does nothing), weights rows in mid-jump 0.1,
  teaches the critic the `--barrel-screen` reward cut at lost lives, and keeps the actor
  and the critic that did best on the held-out games. `--examples` takes several folders.
- `run_episode` records `first_screen_lives` (lives when the first screen is cleared,
  else None); `summarize` and `eval_policy.py` report `first_screen_clears`,
  `first_screen_two_plus_lives` and `first_screen_clean` from it.
- A seed fixes a Donkey Kong game only for the first game of a MAME process. The game's
  random number (`$6018`) adds up a count of its idle loops (`$6019`), and after
  `machine:soft_reset()` both come out different from a power-on boot's and from one reset
  to the next, even with no game played in between. The rest of work RAM is the same after
  every reset apart from stack leftovers, and nothing in `KillscreenEnv` carries over, so
  what differs is inside MAME; which part is not known. The same seeds in the same order
  repeat exactly in a new process, so `eval_policy.py` results for a seed change with
  `--workers` but not from run to run. Pac-Man was checked the same way: its RAM and its
  games are the same after a reset as in a new process.
- The ladder table at `$6300` is in `[ram]` as three `[[ram_records]]` arrays
  (`ladder_pos`, `ladder_y0`, `ladder_y1`). `mario_jump_frames` and `oil_lit`
  were added too. The added RAM fields change `state_keys()`, so the old DK
  `pixels+ram` checkpoints no longer match the current env; re-evaluate only with a
  matching game file.
- Combined jump actions: `games/dkong.toml` now has `jump_left` and `jump_right`
  (direction+jump). Research notes live in `arcade-autopsy/docs/games/donkey-kong`
  and its `donkey-kong-*.md` articles: jump is 42 frames / 21 px with no air
  control, landing pause 4 frames, fall >= 15 px kills; ladders need `up` at the
  right X; on level 1 the bottom ladder near x=99 is broken and x=201-203 is full;
  first barrel is always wild and lights the oil, second/third never wild, then
  1/16; holding toward a barrel steers it down a ladder; RNG is old_random +
  frame_counter + idle_loop_count, so DK recordings desync on different MAME
  timing; kill screen is level 22.
- MARP DK recordings downloaded to `data/recordings/{zip,inp}` (gitignored) replay
  their inputs on MAME 0.289 but desync and die early, so they are route/timing
  references, not exact state-action examples. A self-recorded DK clip replays.
- `scripts/collect_dkong_teacher.py` generates level-1 demonstrations from a small
  hand-written teacher (ladder route, barrel jumps, waits for barrels above ladders)
  into `data/dkong_teacher/` (gitignored). `plan_games.py --game dkong` has replaced it.
  Over its 100 recorded games (seeds 80000-80099) the teacher climbs 113 px on
  average (46-143, jumps excluded) and scores 235 on average (0-1000, 0 in 23 games). `checkpoints/teach/dkong_view.pt`
  (30k updates) matches it at 94% action accuracy and evaluates at score 225 sampled
  and 280 greedy, height 112.2 and 114.2, ladder steps 319 and 341, ladder in 20/20
  games either way, no screens cleared yet. Those games and checkpoints were made
  with a route that went up the broken ladder at x=107 (ladder table slot 19), where
  Mario stops near y=95 (the 143-147 px heights in the saved evals), so the teacher
  never showed the way past it. The route now uses the
  full ladder at x=203; with it the teacher cleared the first screen in 2 of 12 games
  (seeds 80000-80011). The examples and checkpoints have not been remade.
- `killscreen.dkong_planner` plans the barrel screen (`screen == 1`, any other raises)
  with `save_state` / `load_state`, holding the env's last action before every load as
  the Pac-Man planner does. Every 5 steps it tries what is left of its plan, two plain
  walks to the top and 14 random plans for 40 steps, replays the best 4 three more times
  and follows the best. Girder heights and full ladders are constants in
  `killscreen.dkong_route`; a broken ladder counts as a dead end. Each planning step
  leaves the live game exactly one frame on. It plays about 2.6 env steps/s
  per process with 6 running.
- `plan_games.py --game dkong` records its games as
  `{actions,held,scores,states,keys}.npy` and stops each when level 1 is cleared (games
  recorded before the rivet planner existed stop at the first screen clear and have no
  `held`, the action the game was last given at each state). Events are
  `["died", level, bonus_left, step]`, `["cleared_barrels", level, lives, step]` and
  `["cleared", level, lives, step]`, which used to mean the barrel screen;
  deaths come from the lives counter, as a bonus-timer death does not show in
  `mario_alive`. Scores are in pixels left to the top (deaths below -260, a
  clear up to 400).
- On seeds 100000-100011 (sticky 0.25, start delay 0-30) the planner cleared the first
  screen in 12 of 12 games, 8 without losing a life, in 375-803 steps. Those seeds were
  also used to choose its settings. Before that, `walk` turned back on the last two
  steps of every full ladder but the top one, so only a plan's set `up` moves got Mario
  off a ladder. The prototype with that fault cleared 9 of 12 on the same seeds (13
  lives lost against 4, twice the steps), and the repo planner played its first 6 games
  step for step. Games in `data/dkong_plans/first` (seeds 110000-110159) were recorded
  with the fault: their move is the plain walk's on about 60% of live steps, against 81%
  in the 12 games above.
- `dkong_combo` (1.2M steps, 32 envs, `pixels+ram`, combined actions, height
  shaping, default sticky/delay) reached a ladder in 5/20 sampled eval games but
  climbed only ~4.6 px on average and scored 120 ± 24; old shaped/unshaped
  checkpoints scored 220 ± 39 / 250 ± 49 under the same settings. Greedy gate
  still ties at 0. Combined actions alone are not enough.
- `dkong_view` (1.2M steps, 32 envs, `obs_mode=dkong` from scratch) scored 165 ± 37
  (best checkpoint 190 ± 34), height 3.2 px, ladder in 6/20; the feature view alone
  also did not climb meaningfully. `dkong_teach_ppo` (1.2M steps, lr 5e-5, resumed
  from the teacher imitation checkpoint) scored 410 ± 45, height 114.5 px, ladder
  steps 285, ladder in 20/20, screens cleared 0. Those are sampled; the
  height did not move from the imitation checkpoint's 112.2. The greedy gate scored its
  three checkpoints 335, 335 and 385 and promoted `step_1196032.pt` to
  `checkpoints/dkong_champion.pt`. Gate reports are under `reports/`;
  `scripts/eval_dk_sample.py` made these sampled-policy numbers, with the 160-value view.
- Scripts accept `--game` as a name (`dkong`) or a TOML path.
- Do not edit `games/pacman.toml` or the training-imported modules while a
  training run is alive: the gate reloads the TOML with the already-imported
  loader and will crash on new keys (happened once).

### Rivet screen

- Final test, run once: on seeds 30000-30099, 49 of 100 games cleared level 1, one short of
  the mark of 50 set beforehand; 76 reached the rivets and 27 cleared them without losing a
  life there. The nets are `checkpoints/dkong_route/ppo1/step_05996544.pt` (barrels) and
  `checkpoints/dkong_rivets/rivets_best.pt` (PPO step 5,999,616; 61 of 100 on 92000-92099 and
  115 of 200 on 92100-92299, both used to pick it). Do not use 30000-30099 again.
- `killscreen.dkong_rivet_route` holds the map, the cost of the shortest way (in frames, over
  every set of rivets left), `walk`, `guard`, `rivet_reward` and the `RivetScreen` wrapper.
  `guard` keeps every planned move out of gaps, off the floor ends and Kong, and lets go of
  the jump button before the next jump, as the game jumps only when it goes down.
- `killscreen.dkong_rivet_planner` follows `dkong_planner`'s rules for saves and loads. It
  takes the plain walk without a search when four tries of it all live and gain over 96
  frames, and no fireball is straight above or below Mario. Its `scores` are in frames left
  (a death below -4000, a clear up to 4000), not the barrel planner's pixels. The prototype with the same moves cleared the screen in 42 of the 43 games that
  reached it on seeds 100250-100299, 39 without losing a life there. Like the barrel planner it
  sees the game's random number.
- `obs_mode="rivets"` (`killscreen.dkong_rivet_view`, 214 values) is zeros whenever Mario is not
  in play on that screen. Add values only as a new entry at the end of `PARTS`: a joined
  checkpoint reads the first values its net was trained with, so older nets still play. New
  RAM fields for it go into `games/dkong.toml`; recorded games hold only the fields that
  existed when they were made.
- `obs_mode="dkong+rivets"` is a Dict of both views and `turn`: 1 barrel net (every other
  screen too), 2 rivet net, 0 noop while Mario is not in play on the rivets.
  `scripts/join_nets.py` saves two checkpoints as one (`killscreen.ppo.NetsByTurn`);
  `load_checkpoint`, `eval_policy.py`, `gate.py` and `plan_games.py --policy` take it. A rivet
  net alone cannot play a full game.
- `train_ppo.py --rivet-screen DIR --barrel-net CKPT --obs-mode rivets` starts from the states
  `save_arrivals.py` wrote to DIR (keep them under `data/`). Every checkpoint is saved alone and
  as `step_N_joined.pt`, which the gate plays and may promote to `dkong_champion.pt`. A joined
  checkpoint cannot be a `--barrel-net` or `join_nets.py --barrels`, so `train_ppo.py` refuses
  the champion file as `--barrel-net`; give it `dkong_route/ppo1/step_05996544.pt`. An episode is
  one life; the next reset plays on to the next life. The prototype's critic-only first
  updates were not ported, and nothing has been trained with these commands yet.
- The rivet fields (`rivets_left`, `rivet_<i>_present`) added 9 keys to `state_keys()`. That
  changes only the `pixels+ram` view of Donkey Kong, whose checkpoints already did not match.
  The `dkong` view, saved games (they carry their keys) and the other games are not affected.
- `two_plus_lives` and `clean_level1` count the starting lives less those lost on level 1,
  since an extra life won on the way hid a lost one. `first_screen_*` still compare lives held.
- The planner's live test needs a state: set `KILLSCREEN_DKONG_ARRIVAL` to a file from
  `save_arrivals.py`, or it is skipped.

## Third game: Q*bert (environment only, nothing trained)

- `games/qbert.toml` holds the RAM map, read out of the game's own 8088 code and checked
  against the screen. Checked in play: score, level and round against the digits on the
  screen in all 2,671 sampled frames, cube colours, discs, and every enemy kind in the
  game's lists. Rounds up to level 9 were looked at with the factory "start = advance"
  switch, not played.
- MAME refuses to start `qbert` without the speech chip's internal ROM
  (`votrsc01a/sc01a.bin`), which has no authorized source. The game file has a blank
  stand-in, so speech is wrong. Three games played the same with random
  bytes in its place. Do not look for the real one. `qbert.zip` is still needed.
- `level` counts rounds from 0. After level 9 round 4 it drops from 35 to 32 and level 9
  repeats, so there is no kill screen in the round counter and it tops out at 36.
- A hop takes 35 frames: 25 in the air, then 10 until the next can start. Input during a hop
  is ignored and holding the stick repeats the hop. With `frame_skip=4` most steps do
  nothing (8.75 steps a hop); 5 and 7 divide 35 and stay in step with the hops.
- Nothing in the game varies by itself. Its random number starts at 0x6A17 every game and
  moves on only when an enemy arrives, so the nth enemy always takes the same turns. Which
  enemies come follows a list per round; the wait for the next one shrinks with the cubes
  left. Coily follows Q*bert, and only in his turns does the player change an enemy's path.
  Variety comes from the player, sticky actions and the start delay.
- A soft reset does not clear RAM: `cubes_left` and the fraction of Q*bert's position carry
  over, and some games run a frame late. The same seed after a reset usually gives the same
  game but not always (6 of 7 repeats). The same seeds in the same order in a new process
  repeat exactly.
- Deaths and cleared rounds have no status byte; watch `lives`, `level` and `qbert_off`.
- The random policy scored 101 ± 14 over 20 games (seeds 50000-50019) and cleared no round.
- From level 3 on hopping on a finished cube undoes it, and on level 3 the cube pays 25
  points again each time, so a score-only reward can be farmed there. By the game's code
  level 5 can be farmed too (not tried).

## Results site

- GitHub Pages serves `docs/` on master at https://brianleach.github.io/killscreen/. It is
  plain HTML with no build step: `index.html` is the home page, each game has its own page
  (`pac-man.html`, `donkey-kong.html`, `qbert.html`), `style.css` is shared and pictures are
  PNG files in `docs/img/`. Keep the numbers in step with the README, on the home page's
  cards too.
- To add a game: copy `qbert.html` to a new page and change its title, descriptions and
  text; add one card to "The games" in `index.html` and name the game in that page's
  `description`; add one link to the "Games" navigation. There is no shared header file, so
  paste that same line into every page, with `aria-current="page"` only on the page's own.
  Pictures in a `shots` list are shown 7:9 unless `style.css` has a rule for the game's
  shape, as `.shots.qb` and `.shots.dk` do.
- Links between pages are relative, because the site lives under `/killscreen/`. Keep the
  `pac-man` and `donkey-kong` ids on the home page's cards: old links point to them.
- `tests/test_site.py` checks links, anchors, pictures, alt text, heading order, the
  navigation on every page and that each game has a card.

## Layout

- `src/killscreen/` - Python package (MAME bridge, game loader, env, text obs,
  maze and Donkey Kong barrel and rivet views, planners, distill, eval, PPO)
- `games/` - per-game TOML definitions
- `scripts/` - CLI entrypoints (smoke, bench, train, eval, gate, export,
  gameplay eval, Flywheel scorer)
- `flywheel/` - Flywheel config for the Pac-Man distillation
- `docs/` - Flywheel integration design and proposals, plus the results site (see above)
  and the logo and favicon files that it and the README use
- `reports/` - champion/candidate gate reports (tracked; small markdown)
- `tests/` - pytest suite
- `mame/` - Lua scripts loaded by MAME at startup
