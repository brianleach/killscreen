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
- Primary target: Linux (torch on ROCm or CUDA). macOS nice-to-have.
- License: MIT

### Torch and hardware

Training results in this repo were produced on an AMD Strix Halo GPU with ROCm
(gfx1151). The `train` group pins the ROCm build from AMD's gfx1151 index for
reproducibility. For NVIDIA CUDA or macOS, replace the pinned torch version in
`pyproject.toml` with `torch>=2.9`, remove the `torch` entry from
`[tool.uv.sources]`, and install a matching PyTorch wheel (for CUDA, use the
index at https://download.pytorch.org/whl/). CUDA is not tested yet; a
side-by-side AMD/NVIDIA comparison is future work.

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

`MameBridge(draw=False)` starts MAME with `-frameskip 10` (2 pictures drawn in 12) and refuses a
pixel read. `KillscreenEnv` asks for it when the view is made from RAM and `render_mode` is not
set; `text` still draws. The game is the same: with and without drawing, all work RAM, sprite RAM
and tilemap bytes were equal after each of 31,911 steps on all eight games (random play, sticky
actions, save, load, soft reset), and so were the state, view and tilemap in 10 games of trained
nets on Pac-Man, Ms. Pac-Man, Donkey Kong, Frogger and Q*bert. For Q*bert those bytes were
0x0000-0x0FFF and 0x3000-0x3FFF. Its 0x1000-0x1FBF and 0x2000-0x2FFF were equal over 1,511
steps. Six bytes at 0x1FD8-0x1FE6 differ from one process to the next with the same setting
too (3 of 6 pairs of 605 steps). States saved with
drawing play on the same without it, and the other way round (300 steps from each of six states a
game, all eight games). A game recorded without drawing replays the same with it (one each of
Pac-Man, Donkey Kong, Frogger and Q*bert). A new game whose hardware finds collisions
while it draws could differ: check it the same way.
MAME's CPU time per frame, median of 160 turns of 100 frames, falls by 23% on Frogger, 16% on
Donkey Kong and Donkey Kong Jr. and 3 to 6% on Pac-Man, Ms. Pac-Man, Q*bert and BurgerTime;
Centipede gains nothing.

The bridge sets `OSDPROCESSORS=1` for MAME unless it is already set. Without it Donkey Kong
gets three worker threads that make it no faster: 2,000 steps of 4 frames took 5.7 CPU
seconds without and 3.0 with it, at 525 and 616 steps/s (mean of 4 runs each on a busy
machine). Pac-Man and Q*bert get no worker threads, so it changes nothing for them. Over
1,500 steps Pac-Man's decoded state was the same either way.

`[[blank_roms]]` in a game file (`set`, `file`, `size`) names device ROMs that nobody
supplies. The bridge writes that many zero bytes to its session temp folder and adds the
folder to the end of `-rompath`, so a real file in the user's folder wins. Use it only for
chips the game's program does not depend on, such as speech.

`[axes]` in a game file names trackball and dial fields. MAME's `set_value` on them sets the
position, not the speed, so the bridge keeps each position and adds the action's turn before
every frame. The position is not in MAME's save state: `SAVE` writes it to `<state>.axes` and
`LOAD` reads it back, as a soft reset restarts the script. `keep_state` and `add_state` take
both files.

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
- `obs_mode="maze_ahead"` (Pac-Man only, `killscreen.pacman_ahead.AheadView`, 126 values) is
  the maze view with 18 values at the end. For up, down, left and right: the share of
  Pac-Man's runs that way still alive after 12 tiles and after 24, the longest run, and the most
  dots eaten by a run that lives. The runs are played against the ghosts' own rules
  (targets, speeds, turning round when the clock says so). The last two values are scatter
  and the time to the next change, from `mode_timer`. Ghosts in the house and frightened
  ghosts stand still in it. It costs about 1.3 ms a step, where the bridge to MAME takes 0.8, and up to
  about 24 MB per env for the runs and ghosts' exits it has worked out. Its sums must keep their order: a
  hurried Blinky is exactly as fast as Pac-Man and rounding decides ties.
  `tests/fixtures/pacman_ahead.npz` pins the values to the last bit on made-up states.
- The view's ghosts are close to the real ones, not the same: over 18 games (seeds
  310000-310017) a ghost was on the tile the view put it on in 92% of cases after 16 frames
  and 57% after 256 (within one tile: 96% and 78%). The early misses are another turn at the
  first junction: the view picks a ghost's turn on arrival, the game a tile before. On the
  first step after a reset, a lost life or a new level the headings are unknown and every
  ghost counts as going up, which was right in 3 of 22 cases. `SPEEDS` and `FRIGHTENED` follow
  the game's level table at `$0796`. Until the `near_deaths` training they stopped at level 5, so
  `pacman_ahead_best.pt` was trained and had its final test with level 5's hurry counts on level 6.
- `obs_mode="maze_turns"` (Pac-Man only, `killscreen.pacman_turns.TurnsView`, 150 values) is the maze
  view with the ghosts' headings and reach taken from their eyes, then for up, down, left and right the four values of `maze_ahead` and two chances to live 24
  tiles when turns are missed (if he takes the way now, if he only tries to), the way each ghost's
  eyes show (4 each), and the two about the clock. It needs the `<ghost>_sprite` fields. 3.9 ms a call
  on a busy machine (`maze_ahead` 1.8) and up to about 45 MB per env. `tests/fixtures/pacman_turns.npz` pins it
  to the last bit; `maze_ahead` is unchanged.
- How Pac-Man's ghosts move, measured frame by frame: at the middle of a tile (`x & 7 == 4` and
  `y & 7 == 4`) a ghost chooses how to leave the next tile, and its picture shows that two or three
  frames later. Told to turn back by the clock, it does so at the next middle. Speed is percent / 80 pixels a
  frame. Ghosts are slow on tunnel columns 0-4 and 23-27, and the lane has 32 more pixels off the screen. Blinky
  hurries only once Clyde is out of the house. While an energizer works, Blinky's and Pac-Man's
  sprite slots are swapped.
- `MISSED` and `MISS` in that view are measured with the usual 4 frames a step and sticky 0.25. They are fixed,
  whatever the env is given.
- Known fault, left in because `pacman_turns_best.pt` was trained on these values: `TurnsView._tree(start, only)`
  hides the other ways out of `start` for the whole run, so a run that comes round to `start` again leaves it only by
  `only` or ends there and counts as lost. It touches only the way back's chance "if he only tries to". Mended, the view differed in
  43 of 85,532 steps (0.22 at most) of 16 games of that net on 508000-508015; do not mend it without training again.
- Checked in review on those 16 games: the view worked out again from the saved states gave the recorded values in
  every step, also with its caches emptied before each step (16,817 steps), and `maze` and `maze_ahead` gave
  master's values in all 85,532. The games reached level 7, so the speeds from level 9 on were only run on made-up
  states (no crash, finite values). Seeds 508000-508015 are played.
- `feature = false` on a `[ram]` field keeps it in `env.last_state` and out of the
  `pixels+ram` vector, so checkpoints trained before the field was added still fit.
- `killscreen.eval.run_episode` records `lives_by_level` (lives when each display level
  starts) and `lives_lost_by_level`. `summarize` and `scripts/eval_policy.py` report
  `level1_clears`, `two_plus_lives`, `clean_level1` and `level2_clears`, plus `mean_level1_dots`
  from `dots_by_level`. It also records `max_height` (excluding jumps), `ladder_steps`
  and `screens_cleared` from `env.last_state` for Donkey Kong. `eval_policy.py
  --workers N` evaluates a checkpoint's seeds in parallel; use `--sticky-action-prob
  0.25 --start-delay-max-frames 30 --max-steps 30000` for the 100-game Pac-Man tests.
- `[counters]` in a game file adds state the env counts itself. A reset starts them at 0, also
  one from a saved state (`options`); practice starts bring theirs back.
- `[[broken]]` in a game file names conditions under which the machine no longer runs the game.
  The step that meets one ends the episode and returns the observation and info of the step
  before, with reward 0; `last_state` stays the step before's too, `last_vram` does not.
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
  must be a path/name, not a GameDef). Measured on a 32-thread CPU
  (frame_skip=4): N=1 1403, N=4 3860, N=8 5213, N=16 6412 steps/s. Raw bridge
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

- `eval_policy.py --record DIR` writes each game to `DIR/<game>_<seed>.inp` for MAME's own
  `-playback` (commands in `docs/training.md`; keep DIR under `data/`, never commit the files).
  `KillscreenEnv(record=PATH)` and `MameBridge(record=PATH)` do it. Playback does not make the
  soft reset, so nothing after one replays (tried on Pac-Man, Donkey Kong and Frogger): the game is
  played on the first boot, one MAME process per game, and a second reset raises.
  So do `load_state` and `write`, which the file cannot hold: no practice starts, planners or
  `start_at`. A Donkey Kong seed gives another game than without `--record`: do not
  compare them seed by seed. Seeds 990010-990011 gave the same results both ways on Pac-Man, Frogger
  and Q*bert. Trackball games are refused: played back, a Centipede recording differed from the
  first random action on (400 of 405 steps).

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
  `--maze-view maze_ahead` records that view instead. `pretrain.py --shares` gives the part
  of each batch drawn from each `--examples` folder, and a `learn.npy` in a game folder marks
  it as a part of a game: only its True rows teach the actor and none teach the critic.
  `--policy` takes only checkpoints that play from the view being recorded. Keep its
  seeds apart from the test seeds: 10000-10019, 30000-30099 and 70000-70099, and from
  90000-90099, which picks checkpoints.

## Training and gate conventions (milestone 4)

- Practice starts: `train_ppo.py --practice-prob P` starts that share of training
  episodes from states each env saved when `[practice].field` dropped to a
  `save_at` value (last 40 kept per env). Evaluation never uses them. Episode
  records carry `practice_start`, and the printed averages skip those episodes.
- `train_ppo.py --near-deaths SHARE` (Pac-Man, `killscreen.pacman_lives`) pays only for dots,
  clears and lost lives and starts that share of the episodes 15 to 60 steps before a life the
  env lost itself. These end after 120 steps, and an episode cut short like that is credited
  with the critic's value of its last observation. `killscreen.near_death` saves the states, for
  Donkey Kong's `--starts` too.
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
  cp312 build). Do not switch it to PyPI ROCm wheels on the reference setup.
- Known result (Dec 23, 2026): `checkpoints/pacman_ahead_best.pt` (view `maze_ahead`, copied the
  planner, no reinforcement learning) cleared level 1 in 98, level 2 in 66 (mark set beforehand:
  50), level 3 in 35, level 4 in 19 and level 5 in 9 of 100 games on seeds 50000-50099, which are
  spent; 73 with two or more lives, 25 clean, score 9,370. On 99000-99599 it cleared level 2 in
  386 of 600 against `maze3`'s 190.
- Best player (Dec 24, 2026): `checkpoints/pacman_turns_best.pt` (view `maze_turns`, sha256 4327c3ba...), a copy
  of the same 789 games. Final test, run once on 151000-151099, whole games: levels 1 to 7 cleared in 100, 95,
  76, 66, 40, 22 and 5 of 100, level 8 in none (mark: level 2 in 80); 97 with two or more lives, 67 clean, score 14,530.
  Do not use those seeds again.
- Practice before it, 300 whole games on 502000-502299: levels 1 to 8 in 300, 272, 221, 205, 124, 63, 22 and 9,
  `pacman_ahead_best.pt` in 295, 189, 77, 37, 7 and 0 from level 6; score 14,484 against 8,607. Compare the two
  on these, not on their final tests, which are other games. To level 2 on 501000-501299, which chose the
  net: the two seeds 269 and 283 of 300, `pacman_ahead_best.pt` 189, `view_old_s1_pub.pt` 202. Which change to
  the view gave the gain was not tested. Used seeds: 500000-500020, 500100-500499, 500900-500915, 501000-501299
  and 502000-502299.
- `pretrain.py` was given `pacman_near.toml`, which has no sprite fields, so the net's `game` was set to `pacman`
  afterwards. The nets as trained are in the local gitignored `data/nets` folder.
- To judge a view before training: take a net's lost lives, set a threshold that flags 5% of ordinary
  stretches of 14 steps, and count the lives flagged 15 to 2 steps before. `maze_turns` flagged 84% of 645 and
  `maze_ahead` 48%, and the copies followed. Scripts and rules are in the local
  gitignored `data/tools/pacman_turns` folder, also those that work the view out for old games, and the games' results in
  `data/nets`. The recorded games and the output of the view's own tests (the flags, the ghosts' places, missed turns)
  were not kept, so those figures cannot be checked again without playing new games.
- The agent before `pacman_ahead_best.pt` (`maze3`) uses the maze view, copied the planner and had three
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
- `maze_ahead` copies (December 23): trained from scratch with the settings above on the 789 games
  in `data/plans/all`, their 18 new values worked out from the saved states. Level 2 clears of
  300 on 99000-99299: `maze3` 99, `maze4` 96, old games only 192, plus 1,631 segments from before deaths
  197 (20% of each batch) and 186 with 750 of them (5%). On 99300-99599: `maze3` 91, the 197
  net 189, one more round from it 189 (20%) and 200 (30%). So the view gave the gain and the segments nothing
  measurable: nets trained on them do better on those segments and no better on held-out ones.
  Do not repeat correction rounds or segments from before deaths; look for what the view leaves out.
  `data/pacman_near.toml` needs `mode_timer` for this view. Three old-games copies got 65, 61 (resumed from `maze3`) and 54 of 100 on 295000-295099, so
  differences of that size between single nets mean little. Nets and scripts are in
  the local gitignored `data/tools/pacman_corrections` folder.
- PPO from `pacman_ahead_best.pt` with `--near-deaths` (1M steps, `near_deaths_trial`): level 2
  in 195 of 300 against 189 on 147500-147799, 12 more needed for a full run, so none was started.
  Multiply a planner copy's last layer (`--resume-logit-scale` 6) before PPO: drawn moves cleared
  level 2 in 0 of 40 games without it and in 26 at 8, the likeliest moves in 27. Fix the view first: 8 steps before a
  lost life it still called the wanted way safe in 82% of 254 cases, and it does not know sticky
  actions (`maze_turns` was made for both; the 82% was not measured again). Scripts and results are in the local gitignored `data/tools/pacman_ppo2` folder.
- `eval_policy.py --mark COUNT GAMES` starts no more games once the mark is out of reach and ends
  with `STOPPED EARLY`: never quote such a result. A mark takes the counts of `eval.game_counts`,
  to which each game adds 0 or 1. Workers keep their own seeds in the same order, so the games
  played are those of a run without it.
- `train_ppo.py --gate-mark COUNT GAMES STEP` ends a run at the first gate from STEP on below the
  mark, with exit code 3. The gate hook tells `ppo.train` by returning True.
- Run `check_reward.py` with a new run's options before training. It builds its env through
  `train_ppo.training_env`: put new env options there, not in `main`. It says only that the reward
  pays the plain way more than standing still or random moves, not that PPO will learn it. With
  `--near-deaths` it judges nothing: the nearest-dot player runs into the ghosts.
- Heavy jobs (training, recording planner games, long evaluations) go through
  `scripts/jobs.py run --name NAME [--total N] -- COMMAND`, from any checkout: one runs at a time,
  in order. `--light` is for a small job beside a heavy one. `jobs.py list` shows what runs, waits
  and has gone quiet. Do not start one from inside another (refused), and do not kill `jobs.py` with
  SIGKILL: its command runs on until the next job of that kind stops it. The list is in
  `data/jobs/` at the repo root.
- Train one run at a time. On CPU, PPO runs at ~600 steps/s from pixels
  (`OMP_NUM_THREADS=14`) and ~2,700 from the maze view.

## LLM distillation / Flywheel (milestone 6)

- `scripts/export_teacher.py` -> `data/pacman_distill/{train,eval}.jsonl`
  (Flywheel `messages` rows; eval rows carry `meta.teacher_action`).
- `flywheel/pacman.yaml` with `root: data/flywheel` so all Flywheel state
  stays under gitignored `data/`. Run the Flywheel CLI from a checkout; set
  `FLYWHEEL_PYTHON` to the Python environment with the LoRA training
  dependencies. Stop other GPU workloads before a ROCm training run.
- Scorer: `scripts/flywheel_scorer.py` (1.0 = parsed action matches teacher).
  `scripts/gameplay_eval.py` runs the adapter through `KillscreenEnv` text mode.
- Do not modify the Flywheel repo; proposals go in `docs/flywheel-proposal.md`.

## Second game: Donkey Kong (milestone 7)

- Best player (Dec 30, 2026): `checkpoints/dkong_level3_conv.pt`, six nets joined
  (`dkong_wide+dkong_levels+conveyors+elevators+rivets+later_rivets`: `dkong_barrels_best.pt`,
  `dkong_later_barrels_best.pt`, `dkong_nets/dkong_conveyors_l345.pt`, `dkong_nets/dkong_elevators_crossing.pt`,
  `dkong_rivets/rivets3_best.pt`, `dkong_rivets/dkong_later_rivets.pt`). Final test, run once on
  460000-460199, full games with a new MAME process per game: level 3 cleared in 66 of 200, level 4 in 6,
  mean score 39,809. Reached and cleared: 1-1 200/194, 1-4 194/186, 2-1 186/180, 2-3 180/178, 2-4
  178/161, 3-1 161/138, 3-2 138/117, 3-3 117/97, 3-4 97/66, 4-1 66/41, 4-2 41/28, 4-1 again 28/15, 4-3
  15/14, 4-4 14/6, 5-1 6/1, 5-2 1/0. Do not use those seeds again.
- Selection for the new conveyor net, 200 fresh full games on 450000-450199 with a new MAME process
  per game: level 3 conveyors cleared 124 of 143 arrivals against 111 of 143 for the old net, lives
  lost there 66 against 98; level 4 arrivals 62 against 57; level 4 clears 5 against 6. Direct starts
  with three lives on 437000-437299: level 3 93/100 both, level 4 90 against 85, level 5 84 against
  76. The new net was trained on 240 planner games on levels 3 to 5 (seeds 435000-435279, 80 each);
  its held-out loss was best at update 600. The old conveyor net stays in
  `checkpoints/dkong_level3_best.pt` (Dec 24 best player: 61 of 200 on level 3 and 5 on level 4, seeds
  183000-183199, used up).
- A 2M-step PPO run on the later rivets net with 100 arrivals and 61 starts from levels 4 and 5
  (`dkong_later_rivets_l45`, seeds 432000-432199) did not clearly improve it: 82 against 81 level 4
  clears and 69 against 73 level 5 clears on those 100 seeds. The old later rivets net was kept.
- `eval_policy.py` plays each worker's seeds in one MAME process. Changing a policy can change the
  games of later seeds in that worker, even on screens the policy does not play. Compare policies
  with a new MAME process for every game (scratch script `data/tools/dkrivets4/full.py`).
- Practice 410000-410199 gave 42 on level 3 and 5 on level 4. Quote it with the 61, or 103 of 400: the two
  differ by about 2.2 standard errors. The mark was the practice count less two standard errors, rounded
  down to a multiple of 5, a rule written before practice (`data/tools_r4/final_rule.txt`,
  with both result files). Script: `data/tools/dkconvey/full.py`.
- Level 3 is not shown to be better than before: the five nets of `dkong_level3_candidate.pt` (older
  elevator net, one rivet net) cleared it in 15 of 100 (164000-164099) and 49 of 200 (406100-406299), and 53
  of 200 with the later rivet net. Level 4's elevators went from 1 of 24 arrivals in those 500 games to 23 of 23.
- `screen_metrics` counts a screen once a level. For the second barrel screen of level 4 count "4-1" in
  `screens_played`; `lost` does not say which visit a life was lost on.
- The four-net player before it, `checkpoints/dkong_level2_best.pt`: final test on 155000-155199 (used up),
  level 2 cleared in 145 of 200 (mark 130), level 1 in 187, none past the conveyors. Practice
  159000-159199: 153 and 178. Script and games: `data/tools/dklevel2_joined/`.
- Level 1 is about 92 of 100 for these barrel and rivet nets (95 of 100, then 187, 178, 188 and 178 of
  200): do not quote the 95 alone.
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
- Known result (Dec 22, 2026, evening): `checkpoints/dkong_barrels_best.pt` (view `dkong_wide`,
  step 5,059,200 of `ppo_dkong_wide`) clears the first screen in 99 of 100 games on seeds
  96000-96099 (95 with two or more lives, 67 clean, 39 lives lost; mark set beforehand: 85). Do
  not use those seeds again. Practice seeds 95100-95299: 192 of 200, against 157 for the net it
  started from; 97000-97299, which picked it among three checkpoints: 295 of 300. Each game had
  its own MAME process and stopped at the clear. It plays only the barrels of level 1 (see
  the rivet screen below for the pair). On later levels it cleared 50 of 100 barrel starts on level 2
  and none on levels 3 to 5, where `dkong_later_barrels_best.pt` plays. It is not the champion
  file. The run ended at 5.3M of 6M steps, reported as `/tmp` out of inodes (cause not
  confirmed: the envs' own files are few, see below), so set `TMPDIR` to a folder on disk for long runs. The settings used are in `docs/games/donkey-kong.md`.
- `obs_mode="dkong_wide"` (`DkongWideView`, 208 values) is the 111 of `dkong`, then 97 more:
  Mario's landing pause, deadly fall, jump direction and last action; Kong's next throw; what
  each barrel shown is doing; and the next three barrels to pass over his next ladder and one
  other on his girder, and to reach him (`dkong_route.barrel_way`, which assumes they take no
  more ladders). `train_ppo.py --resume` widens a `dkong` checkpoint with zero weights, so it
  starts with the same play.
- The view knows a wild barrel before a player can. `next_barrel` (`$6382`) is set one frame
  before `throwing` and is not cleared when the throw ends. A wild barrel is let go 48 frames
  (12 steps) later and a rolling one 96, and the screen is the same for both up to frame 48
  (the blue wild barrel that opens a life is let go after 25 and shows at once). Played with
  the four Kong values zeroed, the agent cleared 96 of seeds 95100-95199, as with them (98
  with only wild and blue zeroed); training without them was not tried. The rest of the view is on the screen: a barrel's ladder bit is set one frame
  before it moves down, and `barrel_way` was within 1.2 steps of the real arrival in all
  69,677 checks of barrels that took no ladder (12 games).
- `train_ppo.py --barrel-screen --starts DIR --start-prob P` uses `BarrelStarts`: P of the
  episodes start from a saved machine and end with that life, half from the `.sta` files that
  `save_dkong_starts.py` wrote to DIR (keep them under `data/`), half from 15 to 45 steps before
  the env's own lost lives. A lost life or a clear is paid at once, and `idle` in the infos
  keeps the wait between lives out of training. The other episodes are whole games, which after
  the first 8 of an env start from one of those 8 saved beginnings with a new start delay. An
  env's session folder holds at most 58 state files and one link per start file used (500
  resets). `--critic-warmup N` trains only the critic for the first N updates, and `--no-gate`
  only saves checkpoints.
- First barrel agent (Dec 22, 2026, morning): `checkpoints/dkong_route/ppo1/step_05996544.pt` (copied to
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
  `docs/games/donkey-kong.md`.
- `pretrain.py` on Donkey Kong games without frames trains for the barrel screen alone:
  it uses only rows where Mario is in play there, copies the recorded action (not the
  planner's scores, so `--score-temperature` does nothing), weights rows in mid-jump 0.1,
  teaches the critic the `--barrel-screen` reward cut at lost lives, and keeps the actor
  and the critic that did best on the held-out games. `--examples` takes several folders.
  It does so for every Donkey Kong screen and view. A merge had narrowed that to `dkong` and the
  rivets for a few hours of Dec 23; no kept net was made then (the logs of the elevator and
  conveyor copies show the best being kept).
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

- Known result (Dec 23, 2026): `checkpoints/dkong_level1_best.pt` joins `dkong_barrels_best.pt`
  with `dkong_rivets/rivets3_best.pt` (377 values, step 5,999,616 of `rivets3_full`). Final
  test, run once on seeds 40000-40099: level 1 cleared in 95 of 100 (mark set beforehand: 60), 99
  reached the rivets, 83 with two or more lives, 61 clean, 34 lives lost on the barrels and 27 on
  the rivets (21 fireball, 4 gap, 2 floor end). Do not use those seeds again. Picked on
  145000-145299: 277 of 300, against 242 for `rivets2_best.pt` under the same barrel net. Clears
  levelled off from about 2M steps. The view, the starts and the waiting charge changed
  together. Commands are in `docs/games/donkey-kong.md`, the test script and per-game results in
  `data/tools/dkrivets3/` (`level1.py`, a new MAME process per game; `eval_policy.py`
  with 6 workers gave the same clears and lives lost on seeds 145000-145005). It was trained on
  level 1 only and also plays the rivets of level 2 (145 of 170 arrivals cleared in the final test).
- The view holds two counters that are not on the screen: `fireball_<i>_wait` (also in the
  forecast's odds) and `frame_clock` (the next fireball). Held at 22 and 128, the pair cleared 90
  of seeds 145000-145099 and lost 46 lives on the rivets, against 91 and 44 with them. A new fireball was in memory a step before it was
  drawn in 5 of 35 cases. The random number (`$6018`) is not in the view, but `frame_clock` (`$601A`)
  is one of the three bytes the game adds up to make it; the idle count (`$6019`) is not in it either.
  Over 12 lives at every frame, a fireball's `end` was set in the frame its climb began (65 climbs),
  never before, and 17 times for a ladder down it did not take, each with Mario not below it. A new
  `way` showed in how it moved a frame later in 460 of 501 changes and within 9 frames in all.
- First pair (Dec 22, 2026), final test, run once: on seeds 30000-30099, 49 of 100 games cleared
  level 1, one short of the mark of 50 set beforehand; 76 reached the rivets and 27 cleared them without losing a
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
  sees the game's random number unless `sees_luck=False` (`plan_games.py --hide-luck`). Its tries
  run in MAME, so fireballs have their real speed; the distances in `STYLES` date from level 1.
- `killscreen.dkong_rivet_forecast` plays the measured fireball rules 96 frames ahead with odds
  and gives the chance that each plan in `PLANS` meets one. Over 2,011 recorded sideways jumps
  it expected 113 deaths and 114 came (every fourth of 1,192 recorded games; over all of them, 8,388
  jumps, 446 expected and 432 came). It does not see how jumps straight up go wrong.
- Fireballs get faster with `difficulty` (`$6380`; code at `$30FA`): they move on 4, 5, 6, 6 and 7
  of 8 frames at 1 to 5. The forecast took every one to be at difficulty 1 until Dec 23, 2026. Over
  the sideways jumps of 150 games from `start_at` (`rivets3_best.pt`) it expected 19 deaths on level
  2 and 50 on level 3, at the real speed 28 and 87, and 34 and 98 came. The last 54 values of the
  view (377 to 431) hold the odds at the real speed; the older ones keep the slow odds, as nets were
  trained on them. From difficulty 3 on, the second and the fourth fireball (slots 1 and 3) are at
  times marked (`+$19` = 2) to take every ladder and stand 255 moves at the top; the view shows the
  standing, not the mark. Two kinds of the new values are not on the screen: the difficulty, and how
  many moves each standing fireball still stands (`frozen`).
- Checked in review on real states (the six nets from `start_at` on the rivets of levels 1 to 5,
  seeds 420000-420004): the first 377 values were master's in all 6,903 rows in play, 708 of them
  with a fireball standing. While one stood its x and `wait` did not change and `frozen` fell by 3
  a step, in all 892 steps (difficulty 3 and 4). `dkong_level1_best.pt`, `dkong_level2_best.pt` and
  `dkong_level3_candidate.pt` played one full game each move for move as on master (420010-420012).
  420020-420021 seeded a two-env `RivetScreen` run. Those seeds are played. In those games the
  fireballs' steps fitted the forecast's pace at every difficulty (ways 1 and 2, `wait`, up a ladder)
  but for two: way 0 went 2.0 and 1.8 px a step at difficulty 3 and 4 where the forecast has 2.25,
  and down a ladder 2.5 at difficulty 4 where it has 3. Not looked into; a mend would change the view.
- `rivets3_best.pt` alone from `start_at`, three lives, 150 games a level (seeds 190000-190149,
  290000-290149, 390000-390149): 149, 142 and 108 cleared on levels 1 to 3, with 36, 77 and 209 lives
  lost. PPO on levels 2, 1 and 3 at 2:1:1 (`rivets4_full`, lr 5e-5, from that net with its weights
  moved to the odds at the real speed) failed its stop check: at 1.0M steps 74, 95 and 208 lives
  lost, at 0.5M 63, 92 and 220. Level 1 got worse beyond chance and nothing got better, so
  it was stopped at about 1.3M steps. Rules and results: `data/tools/dkrivets4/`.
- A net of its own for the rivets from level 2 up (Dec 24, 2026): `checkpoints/dkong_rivets/dkong_later_rivets.pt`
  (sha256 28f1f82a...), step 5,995,520 of `later_rivets`: PPO on levels
  2 and 3 alone, from `rivets3_best.pt` widened to 431, lr 3e-5 falling to 0. One life from `start_at` on
  404000-404399, which chose nothing: 270 and 176 of 400 cleared on levels 2 and 3 against 251 and
  149 for `rivets3_best.pt`. Together that is 5.8 points more (standard error 2.3, p 0.015); level 2 alone (4.8,
  3.3) is within chance. At 1M steps it had 203 of 400 against 183 (402000-402199; 12 more asked).
  Checkpoints from 1M to 5M were level (208 to 219 of 400 on 403000-403199), the last had 229.
- In 200 full games (406100-406299, practice) it made every screen up to level 2's rivets the same
  as without it. There 164 of 174 cleared against 162, with 64 lives lost against 92 (0.14 fewer a game, se
  0.065). Level 3's rivets: 53 of 89 against 49 of 80, lives lost 78 and 79. So level 3 is cleared in 53
  games against 49, which is within chance (39 games against 35 went only one way).
- The rivet planner without the luck is no teacher there: with one life on 400100-400199 it cleared 62
  and 30 of 100 on levels 2 and 3, `rivets3_best.pt` 68 and 37 on the same starts. Nothing was copied.
- The rivets begin the same in full games and from `start_at`: difficulty 1, 2 and 3 and bonus 50, 60
  and 70 on levels 1 to 3, no fireball out (40, 35 and 19 arrivals in games 400000-400039).
- Seeds of that work, all played: 400000-400039, 400100-400299, 402000-402199, 403000-403399,
  404000-404399 (the report, used up), 406000-406005, 406010-406019, 406100-406299, and single tries 407000, 407001,
  407100, 407201-407203 and 407210. It trained from machines of 282000-282299 and 283000-283149.
- `+later_rivets` at the end of a joined mode (`join_nets.py --later-rivets`) gives the rivets from level
  2 up to a second rivet net, with the last turn. It gets the array the first one gets:
  `RivetView` counts the steps it sees, so do not call it twice.
- `RivetScreen` draws its starts (not the env's own near deaths) by level and rivets left, in
  proportion to the share of recent episodes from that group that lost the life, at least `FLOOR`.
  What this did for the later net was not measured apart.
- `train_ppo.py` on a crowded CPU: a minibatch took 134 ms with `OMP_NUM_THREADS=4` and 12 with 1.
- `obs_mode="rivets"` (`killscreen.dkong_rivet_view`, 431 values) is zeros whenever Mario is not
  in play on that screen. Add values only as a new entry at the end of `PARTS`: a joined
  checkpoint reads the first values its net was trained with, so older nets still play. New
  RAM fields for it go into `games/dkong.toml`; recorded games hold only the fields that
  existed when they were made.
- `obs_mode="dkong+rivets"` (or `"dkong_wide+rivets"`) is a Dict of both views and `turn`: 1 barrel net (every other
  screen too), 2 rivet net, 0 noop while Mario is not in play on the rivets.
  `scripts/join_nets.py` saves two checkpoints as one (`killscreen.ppo.NetsByTurn`);
  `load_checkpoint`, `eval_policy.py`, `gate.py` and `plan_games.py --policy` take it. A rivet
  net alone cannot play a full game.
- `train_ppo.py --rivet-screen DIR --barrel-net CKPT --obs-mode rivets` starts from the states
  `save_arrivals.py` wrote to DIR (keep them under `data/`). Every checkpoint is saved alone and
  as `step_N_joined.pt`, which the gate plays and may promote to `dkong_champion.pt`. A joined
  checkpoint cannot be a `--barrel-net` or `join_nets.py --barrels`, so `train_ppo.py` refuses
  the champion file as `--barrel-net`; give it `dkong_route/ppo1/step_05996544.pt`. An episode is
  one life; the next reset plays on to the next life, except after a start near a death.
  `RivetScreen` charges `WAIT_COST` for each step after `FREE_WAIT` without progress. The
  prototype's critic-only first updates are now `--critic-warmup`.
- A 500k-step trial with the 377 values, starts near deaths and the charge, from
  `dkong_rivets/rivets2_best.pt` (322 values): on seeds 98000-98199 its last checkpoint cleared
  level 1 in 127 of 200 games against 117, and lost 103 lives to fireballs against 121. That
  is within chance (26 games against 16 went only one way). The full run went on from it.
- `save_dkong_starts.py --rivets` (needs a joined checkpoint) keeps only machines from before
  lost lives, as `RivetScreen` treats every `--starts` file as near a death. The 232 files
  `rivets3_full` used are in the local `data/dkong_rivet_starts` folder and came from a scratch
  script (`dkrivets3/full.py`: one lost life per game, 15-60 steps before it).
- The lower hammer (x 27, y 140) is taken by a jump on the spot from x 31 or less on the third
  floor. From 48 saved moments near it, the planner without the game's luck cleared the screen
  in 34 lives when left alone and 36 when told to fetch it, so no net is taught to.
- Donkey Kong games recorded before the fireball's `way`, `base`, `wait`, `end` and `frozen` (the
  last since Dec 24, 2026) were in `games/dkong.toml` cannot be used by `pretrain.py --rivet-screen`.
- The rivet fields (`rivets_left`, `rivet_<i>_present`) added 9 keys to `state_keys()`. That
  changes only the `pixels+ram` view of Donkey Kong, whose checkpoints already did not match.
  The `dkong` view, saved games (they carry their keys) and the other games are not affected.
- `two_plus_lives` and `clean_level1` count the starting lives less those lost on level 1,
  since an extra life won on the way hid a lost one. `first_screen_*` still compare lives held.
- The planner's live test needs a state: set `KILLSCREEN_DKONG_ARRIVAL` to a file from
  `save_arrivals.py`, or it is skipped.

- `killscreen.dkong_start.start_at(env, level, screen, visit=, lives=)` sends a game in play
  to any screen of levels 1 to 21, through the bridge's `WRITE <addr>:<byte>,...` command. It
  writes what the game's own "screen cleared" code writes, and Mario can be moved 274 or 275
  frames later. The env then begins again as after a reset (frame stack, views, step count,
  last action), and `start_at` returns what `reset` returns. `WRITE` adds no frame and
  answers `ERR`, writing nothing, when its line is not all address and byte pairs. 52 real
  arrivals (level 1 rivets, level 2 barrels and elevators) had the same level, bonus, timers,
  difficulty, Mario and enemies; the random and frame bytes, score and lives differ. The score
  starts where it was, so the extra Mario at 7,000 points (`$622D`) is still to come on any
  level. Use it for practice and measurements, never in reported full games.
- `obs_mode="dkong_levels"` is `dkong_wide` plus 46 values at the end (254): 6 for the level, 8
  for each of 2 wild barrels, 8 for each of 3 ladders. It needs the `barrel_<i>_speed_part` and
  `barrel_<i>_air` fields, so games recorded before them cannot be used for it.
  `dkong_route.wild_way` works out where a wild barrel lands: within 3.4 px for the opening
  barrel on levels 2 to 5, but up to 35 px off on level 1 once the oil is lit (random bounces).
- The level 1 net loses every life on levels 3 to 5 to the opening wild barrel, about 50 steps
  in. Sampled play never got past it (0 of 300 lives on level 3), so PPO alone has nothing to
  learn from: copy planner games first. The barrel planner cleared 8 of 8, 16 of 16 and 8 of 8
  games on levels 2, 3 and 5, and 6 of 8, 13 of 16 and 6 of 8 without seeing `$6018`.
- `obs_mode="dkong_wide+dkong_levels+rivets"` (any two barrel views, the narrower first) plays
  three nets: `turn` 2 is the second barrel net, for the barrel screens from level 2 up, and 3
  the rivets. Every other screen stays with net 1. `join_nets.py --later-barrels` makes such a
  checkpoint. Two-net checkpoints keep their turns and play as before.
- `DkongPlanner(sees_luck=False)` (`plan_games.py --hide-luck`) writes a random `$6018` before each
  try; the load at the end of the plan restores the live one. `pretrain.py --barrel-view` works
  the wider views out from `states.npy` and `held.npy`, and widens a narrower `--resume` net.
- Elevators (screen 3): `dkong_elevator_route` (map, lifts, springs, `plain_walk`, `guard`),
  `dkong_elevator_view` (`obs_mode="elevators"`, 223 values, of which `dkong_elevators.pt` reads the first 208; add new ones
  only as a part at the end), `dkong_elevator_planner`. In a joined mode `elevators` comes just before `rivets`; without
  it net 1 still plays that screen. Lifts and springs follow a fixed course and are predicted
  exactly but for lifts turning at their ends. A new spring's x comes from `$6018`.
- RAM knows two things early there, and the view leaves both out: a new spring for up to 11
  frames before it shows at the left edge (all but the last frame of that), and a fireball's next turn (`fireball_<i>_way`) up to a step
  before it moves.
- On the down lift "right" can stick, and the lift holds only 11 px each side. Mario stops
  walking at x 124 and jumps to B2 or R1 only from the heights in `TO_B2` and `_lift_move`. Those
  windows were measured: change them only with new trials.
- `plain_walk` alone clears level 2 with three lives in 198 of 200 starts, so compare nets by lives
  lost and always against it on the same seeds. The kept net (`checkpoints/dkong_nets/dkong_elevators.pt`, round 2 of
  3, games 170000-170255, 171000-171227, 172000-172227) cleared 200 of 200 on 153000-153199,
  which picked nothing and are used up. 152000-152099 picked it.
- Without the crossing (see below) the planner without the luck cleared 2 of 50 level 4 screens with one
  life (191000-191049; 42 of the 48 lives were lost on the top ledge). With three lives it cleared 40 of 40 on level 2 and
  24 of 24 on level 3, losing 3 of 43 and 6 of 30 lives. On level 2 it sometimes waits at A1 or R5 until the bonus runs out.
- Springs come every 100 frames on level 2, 80 on level 3 and 60 from level 4 on, whatever
  `difficulty` says. `dkong_elevator_crossing` works out what each move from R10 to the top is worth
  there: 1 to 3 s and 36 MB for each of four timings, worked out when first needed and kept, so up to
  150 MB more in every env process that gets to that ledge (about 3.6 GB with 24 workers). It goes by Mario, the springs
  that show and the action played last, nothing hidden. From 184 saved arrivals (190004-190099,
  190212-190299) it got up in 184, and from 140 machines saved further along the way (190860-190999) in 136:
  the 4 were hit on the last ladder within 8 steps of the start (cause not looked into). The place it
  expects Mario in a step on was a pixel or a rung off in 42 of 732 steps of 12 net games (getting onto a
  ladder or the ledge, and the first two steps on the last ladder); RAM sets it right at the next look. Its hit box (5 px sideways, 7 up or down) is the measured one;
  `HIT_X` and `HIT_Y` in `dkong_elevator_route` are too wide but the kept net's view depends on them.
- `ElevatorPlanner` follows it from level 4 on, in its tries too, and with `sees_luck=False` draws anew
  where a spring that does not show yet came in. Levels 2 and 3 play move for move as before (197000-197009,
  197100-197109). Level 4: 83 of 100 with one life (191000-191099), 50 of 50 with three
  (191100-191149, 6 lives lost), the planner before it 1 of 10 on 191100-191109. None was lost on the top ledge and one fell off R10.
- The view's last part, `crossing` (15 values, zeros below level 4), holds those worths and how far each
  is off the best. Live and worked out from recorded states it was the same in 4,712 rows.
  `pretrain.py --resume` widens an older elevator net for it.
- The net that copied this planner (Dec 24, 2026), `checkpoints/dkong_nets/dkong_elevators_crossing.pt`: final
  test, run once on 196000-196199, level 4 with one life, direct starts: 182 of 200 (mark 160). Do not use those
  seeds again. Lives lost: 8 falls, 7 fireballs, 3 out of time. It plays level 4's elevators in the best player.
- Practice before it: level 4 in 176 of 200 with one life (195000-195199) and in 100 of
  100 with three (195200-195299, 15 lives lost); the kept net 2 and 5, `plain_walk` 1 and 2. Three
  lives on level 2 (195300-195399): 100, 99 and 100 of 100; on level 3 (195400-195499): 93, 93 and 66,
  with 50, 79 and 151 lives lost.
- It was made from the kept net with 260 planner games (192000-192199 level 4, 192200-192259 level 5), 180
  of round 1 (193000-193334) and the kept net's 400 games of levels 2 and 3. On 194000-194099, which chose
  it, the copies cleared 85, 91 and 81 after 0, 1 and 2 rounds. Round 1 against none is within chance
  (12 games against 6 went only one way); round 2 did worse than round 1 (3 against 13). The
  same games without the new part gave 34, 35 and 41, dying to springs on the top ledge.
- What still kills on level 4: the jump off the down lift to R1 (he dies at x 131 or 132, where R1
  begins; not looked at frame by frame), the fireball on C1, and waiting at R5 until the bonus runs out. The lift jump has no
  lower limit on x in `_lift_move`, whose moves are view values, so a mend needs new training.
- Conveyors (screen 2, first on level 3): `dkong_conveyor_route` (map, belts, side ladders, cost
  of the way up), `dkong_conveyor_forecast` (17 plans played 120 frames ahead, and `Rules`, which
  plays by it alone), `dkong_conveyor_view` (`obs_mode="conveyors"`, 342 values; add new ones only
  as a part at the end, and `PLANS` are values too), `dkong_conveyor_planner`. In a joined mode
  `conveyors` comes just before `elevators` and needs it.
- A record's bytes +9 and +$0A are its size, which the game adds to Mario's: a pie kills from 12 px
  off sideways, a fireball from 7. A pie written into an empty slot without them kills from 8.
- The lower belt turns every 510 frames. The middle ones run to the oil while Mario is above about
  y 196 and turn every 384 below. A side ladder is up for 256 frames, sinks for 122 to 124, stays down as
  long as luck has it (2 to 124 frames in 257 cases, half of them 20 or less) and rises for 68.
  RAM holds a new pie for up to 6 frames before it shows; the view leaves
  it out.
- Teach that net only from a planner whose plain way is the rules. With another plain way the two
  differed on 40% of steps and the copies cleared less than the rules alone. Compare a conveyor net
  with `Rules` on the same seeds. Used up: 162000-162099 (choice), 163000-163199 (test), 164000-164099 (practice),
  180000-181079 and 184000-186079 (recorded games).
- The old conveyor net (`checkpoints/dkong_nets/dkong_conveyors.pt`, scripts in `data/tools/dkconvey/`)
  cleared 182 of 200 on 163000-163199, `Rules` 170: within chance, but it lost 0.29 (± 0.10) fewer lives
  a game. Its view holds clocks that are not drawn (`belt_count`, the side ladders' `count`,
  `difficulty`). `pretrain.py --conveyor-screen` counts moves that do nothing on a ladder as noop.
- The conveyor net for levels 3 to 5 is `checkpoints/dkong_nets/dkong_conveyors_l345.pt` (Dec 30),
  trained on 80 planner games per level (435000-435279) and best at update 600 of 6000. On direct
  starts 437000-437299 it cleared 93, 90 and 84 of 100 on levels 3 to 5, against 93, 85 and 76 for the
  old net. Used seeds: 435000-435279 (recorded), 437000-437299 (direct selection), 450000-450199
  (full-game selection), 460000-460199 (final test).
- Later barrel visits: `dkong_later_barrels_best.pt` on direct starts with three lives cleared 86 of
  100 on level 4's second barrel screen and 81 and 77 of 100 on level 5's second and third
  (seeds 452000-452299).
- `eval_policy.py` prints the games that reached and cleared each level and screen
  (`reached_by_screen`, `cleared_by_screen`).
- `train_ppo.py --levels 1,1,2` (with `--starts`) lists the levels each env's games begin on, in
  turn. The trial (`dklevel2_trial`, 1M steps, lr 1e-4) lost level 1 play: its step 761,856,
  picked from four checkpoints on 147000-147019, cleared 165 of 200 on 95100-95299 against 192
  (186 after copying, so most of the loss came from PPO).
  Check level 1 on every checkpoint.
- The earlier pick (`dklevel2_third/step_0475136.pt`, levels 2 to 5 only) cleared 74 of 100 level
  2 barrel screens on 149000-149099 against 50 for `dkong_barrels_best.pt`. It resumed a light
  copy (600 updates at 3e-5) with `--resume-logit-scale 2`. A copy at 3e-4 fitted the planner
  better but played worse, dying to the opening barrel on levels 3 to 5 in greedy play. A likely
  cause, not tested, is that the planner jumps it at varying times. PPO straight from the first trial did not improve level 2 in 508k steps. Compare
  nets on at least 100 starts: a choice made on 40 was wrong.
- The full run (`dklevel2_full`, 6M steps from the earlier pick, lr 5e-5 falling to 0, 8 envs) is
  the best on later barrels: `step_5996544.pt`, copied to `checkpoints/dkong_later_barrels_best.pt`,
  cleared 191 of 200 on level 2 (157000-157199) and 93, 80 and 84 of 100 on levels 3 to 5
  (157000-157099), against 129, 50, 30 and 31 for the earlier pick. Steps 5,586,944 (193, 88, 84,
  84) and 4,571,136 (189, 87, 75, 81) are within the noise. Most lives go to barrels on or just off
  a ladder and to rolling ones, mostly on the fourth and fifth girders.
- Its final test, run once on 142000-142199 with `start_at` on the first barrel screen of each level,
  not full games: 189, 179, 174 and 174 of 200 on levels 2 to 5 (marks 170, 140, 100, 100). Do not
  use those seeds again. Later barrel screens of levels 4 and 5: 86 of 100 on level 4's second
  visit and 81 and 77 of 100 on level 5's second and third, direct starts with three lives on
  452000-452299.
- Earlier on Dec 23 `dkong_later_barrels_joined.pt` (three nets, none for the elevators) reached
  level 2 in 35 of 40 full games (158000-158039) and cleared its barrels in 33; all 33 ended there on
  the elevators. `dkong_nets/dkong_four_nets.pt`, with the earlier pick and the first rivet net,
  cleared level 2 in 24 of 100 (154000-154099).
- Screens (1 barrels, 2 conveyors, 3 elevators, 4 rivets) by level: 1,4 / 1,3,4 / 1,2,3,4 /
  1,2,1,3,4 / 1,2,1,3,1,4, and later levels repeat the fifth.

## Third game: Q*bert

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
- `[[ready]]` in a game file says when the player can act, and `KillscreenEnv(until_ready=True)`
  makes one step last until then: the action for `frame_skip` frames, then noop, sticky
  actions included, with the rewards added up. `env.step_states` holds the state after every
  `frame_skip` frames of the last step. For Q*bert that is one choice per hop. A stuck action
  on a hop's first 4 frames makes a step of 4 frames, after which he is asked again. During
  the pause after a death he looks ready, so those steps also take 4 frames.
- With random hops `until_ready` made 10 times fewer choices for the same game time (24
  against 235 a second in one env, on a busy machine). MAME takes as long as before.
- `killscreen.qbert_route` has the cubes, hops, discs, colour rules and Coily's rule. What a
  landing does was watched in every round up to level 9 round 4: levels 1 and 2 leave a
  finished cube alone, level 3 turns it back to the start, level 4 to the colour between, and
  from level 5 back to the start with two landings to finish it.
- Coily hops towards the cube Q*bert last landed on: up when it is level with him or higher,
  else down, and to its side. That fitted 5,611 of 5,613 hops in the 20 measured games, and
  the other two went after the cube Q*bert landed on during the step.
- `obs_mode="qbert"` (`killscreen.features.QbertView`, 220 values) is worked out from one
  state: for each hop what it does to the cube, how far the next cube to do is, and how close
  the enemies and Coily's next cube are; then the whole pyramid, the rules of the level, Coily,
  the five nearest other enemies, discs and timers; last, for waiting and each hop, the chance
  to live through it and to live on after it. Checkpoints depend on the meaning and order of
  its values.
- The view holds clocks that are not on the screen: every enemy's hop timer, `spawn_timer` (when the
  next enemy comes), `freeze_timer` and `greens_left`. It leaves out the random number, the
  enemies' coming turns and what arrives next, so a new arrival counts as a harmful ball with a
  chance of 0.35 on each cube of the second row.
- `killscreen.qbert_forecast` works those chances out for the next 108 frames from the
  same state: a ball falls to either side and a side walker goes up or across with even chances,
  Coily follows his rule, and a quarter of the inputs are not read (fixed at 0.25 there,
  whatever the env is given). Times in the air by round and kind were read from the game frame
  by frame. On the recorded states no ball in the air was forecast wrong until balls leaving
  the bottom row were followed as well (after: 3 of 832 in the air, 9 of 491 standing), but 154 of 773 side walkers in the
  air were: their two hops start alike and they turn back at the edges. A view takes about
  3.5 ms of CPU (10.9 before December 23, over the same 102,096 recorded states, all with the same
  values). The paths' chances must be added one after the other: rounding depends on the order.
  `tests/fixtures/qbert_view.npz` pins the values to the last bit on made-up states.
- `killscreen.qbert_planner` needs `until_ready=True`. It searches hops on paper (what tries
  have shown of the other enemies, Coily by his rule), weighs the chance of living when
  actions stick, and plays only the best plan in MAME, without sticky actions. A landing must
  be worth less the later it comes (`LATE`), and the cube he stands on is two hops away:
  without those it waited on the last cubes for hundreds of steps.
- On seeds 60000-60019 (sticky 0.25, start delay 0-30) it cleared level 1 in 20 of 20 games
  and level 2 in 19, all with two or more lives, 4 without losing one. It lost 28 lives in 160
  rounds (23 to Coily, 3 to side walkers, 2 to red balls), 3 of them on level 1. A game took
  793 seconds on average with five at once on a busy machine, 14 steps of 4 frames a second. An
  earlier version had played four of those seeds to the end, and its fault showed in them.
- Seeds: 63000-63199 were used to build the planner, 61000-61099 are the recorded games, and
  62000-62099 were the final test (Dec 23, 2026): do not use them again.
- The 100 recorded games (`data/qbert_plans`, 212,679 rows) all cleared level 1, 79 without
  losing a life, and 95 cleared level 2. 184 lives were lost, 21 of them on level 1. One game
  (seed 61032) took 6,933 choices, so the planner can still put the last cubes off for long.
- `plan_games.py --game qbert` writes one row per choice and stops when level 4 starts. Give
  it `--max-steps 8000`. `["died", round, cause, step]` names the nearest harmful enemy just
  before the life was lost; the purple ball that Coily hatches from counts as Coily.
  `eval_policy.py` prints rounds and levels cleared and what lives
  were lost to; `--stop-after-level` counts levels of four rounds.
- Known result (Dec 23, 2026): `checkpoints/qbert_best.pt` copied the planner and had two
  correction rounds, no reinforcement learning. Final test, run once on 62000-62099 (sticky 0.25,
  start delay 0-30, greedy, to game over or 8,000 choices, which 2 games reached): level 1 cleared in 99 of 100 (mark set
  before training: 50), 83 with two or more of the starting lives and 46 without losing one, level 2 in 28, level 3
  in 0; 6.77 rounds, score 39,487. 560 lives lost: 238 to red balls, 168 to Coily, 119 to side
  walkers, 35 off the edge. Do not use those seeds again.
- Practice before it, seeds 63200-63399 with the same settings (2 games reached 8,000 choices):
  it cleared level 1 in 195 of 200 games, 164 with two or more of the starting lives and 89 without losing one,
  level 2 in 53 and level 3 in none. It cleared 6.63 ± 0.10 rounds and scored 37,573 ± 1,090. It lost 1,087 lives: 404 to red
  balls, 336 to Coily, 289 to side walkers and 58 off the edge. Round 7 (level 2 round 3) took
  264 of them. No PPO was run: it was meant for copies below level 1 in 80 of 100.
- Open: round 7 (91 games of the final test cleared round 6, 59 round 7, 28 round 8) and level 3
  (4 of the 28 games that got there cleared its first round).
- On the picking seeds 63000-63099 the three copies cleared 6.15, 6.57 and 6.84 rounds a game
  and level 2 in 6, 27 and 40 of 100. The gains of 0.42 (se 0.16) and 0.27 (se 0.19) passed the
  rule set beforehand, one standard error, so the second round's is not certain. A third was
  not run.
- The copy got good through its view and its targets more than through the rounds. The first
  one cleared 1.3 rounds. Its labels came from a planner that has watched which way the balls
  will turn, so it learned to take even chances. `pretrain.py` now takes 300 (`LIFE`) times the
  risk the view shows off each score (`judged_by_sight`), and gives a hop without a score 20
  less than the worst one. Squared error on the scores made copies that waited forever.
- Forecast faults cost the most: hops start 2 frames after the input, inputs not read a
  quarter of the time turn a last way out into a death, and balls on the bottom row hop off it
  sideways. Counting the unread inputs, with
  waits of 4 frames for 12, took level 1 clears from 78 to 96 of 100 (at most 3,000 choices).
- Copies take far longer over level 2 than the planner (a median of 1,387 choices against 360
  in round 8, for the first copy) and lose lives in that time. In 30 games of the last copy
  (seeds 267500-267529) nearly every lost life began with a hop the view gave 0.9 or better; the
  choices after it were already worse, so the enemies closed in by steps.
- Recordings: `data/qbert_r1` (58 games of seeds 264000-264057, at most 3,000 choices, to the
  end of level 2) and `data/qbert_r2` (265000-265039, at most 8,000, to the end of level 3), both
  with `--policy-share 0.8`. The planner had not played level 3 before: started there with the
  factory switch, it cleared 3 of 6 rounds in 900 choices and stalled on the others.
- Seeds used: 63000-63099 to pick, 63200-63399 for the report, 68000-68005 to compare games after
  the merge, 267000-267529 to look at deaths. 62000-62099 were the final test and are spent.

## BurgerTime (environment only, nothing trained)

- `games/btime.toml` holds the RAM map, read out of the game's own 6502 code and checked
  against the screen. Checked in play on levels 1 and 2: score and pepper against the digits
  in all 1,307 sampled steps, level and life icons, and the pieces. The map codes were right
  in 2,592 of 2,592 moves tried on the six layouts. Levels 3 to 6, 27, 28 and 255 were reached
  by writing the level into RAM, not played.
- The program's opcodes are bit-swapped after a write (DECO CPU-7); MAME's driver says how.
- The game counts lives left over and ends at 0xFF, so `lives` has `add = 1` and reads 3, 2, 1, 0.
- Nothing is random. The same seed gave the same game after a reset (5 of 5) and in a new
  process (3 of 3). Variety comes from the player, sticky actions and the start delay; the
  delay alone gave 9 different games for 12 seeds.
- Every 32 frames the game looks at one kind of enemy and sends one in if there are too few.
  At a ladder they choose by where the chef is. They speed up every 1,280 frames of a life,
  and faster ones start every 4 levels up to 28.
- Six layouts repeat. On level 28 the enemies move about five times as often as on level 1,
  but after about 5,100 frames of one life they all but stop. By setting the level-cleared
  state, clearing level 255 gives level 0 with slow enemies: no hard kill screen.
- The chef takes about 8 steps at `frame_skip=4` from one ladder to the next and climbs at about
  half that speed. He turns onto a ladder only within a few pixels of its middle.
- A piece falls when all four of its parts were walked on, and pushes down the one below. With
  enemies on it, it falls two more floors for each.
- Parts already walked on are only in video RAM, at an address that moves with the piece (see
  the header of the game file). Only the pixels show them.
- The random policy scored 98 ± 35 over 20 games (seeds 50000-50019) and cleared no level.
- 168 of the 419 state fields are the map and do not change within a level.

## Donkey Kong Jr. (level 4 cleared by six copied nets)

- Best player (Dec 31, 2026): `checkpoints/dkongjr_level4_best.pt`,
  `jr_jungle+jr_chains+jr_springboard+jr_later_chains+jr_electric+jr_springboard_later`, joined
  from `checkpoints/dkongjr_nets/dkongjr_jungle.pt`, `dkongjr_chains.pt`,
  `dkongjr_springboard.pt`, `dkongjr_later_chains.pt`, `dkongjr_electric.pt` and
  `dkongjr_springboard_later.pt`. Final test, run once on 673000-673099, whole games with a new
  MAME process per game, through level 4: level 1 cleared in 100 of 100, level 2 in 82, level 3 in
  63 (mark 55, passed), level 4 in 13 (mark 15, missed by 2); mean score 41,585. Screens
  reached/cleared: 1-2 100/100 (11 lives lost), 1-3 100/100 (11), 2-2 100/82 (102), 2-1 82/82 (11),
  2-3 82/82 (6), 3-2 82/70 (70), 3-4 electric 70/63 (29), 3-3 63/63 (1), 4-2 63/48 (40), 4-1
  springboard 48/20 (59), 4-4 electric 20/13 (12), 4-3 chains 13/13 (1). The marks were set
  beforehand from the earlier practice count 65 for level 3 and 15 for level 4. Do not use those
  seeds again. A 20-game smoke on 674000-674019 cleared levels 1 to 4 in 20, 17, 11 and 2.
- Earlier five-net player `checkpoints/dkongjr_level3_best.pt`,
  `jr_jungle+jr_chains+jr_springboard+jr_later_chains+jr_electric`, joined from the same first five
  nets. Final test, run once on 668000-668099, stopped when level 3 is cleared: level 1 cleared in
  99 of 100, level 2 in 82, level 3 in 67 (mark 55, set from practice 667000-667099 which gave 65).
  Mean score 35,356. Screens: 1-2 100/100, 1-3 100/99, 2-2 99/83, 2-1 83/82, 2-3 82/82, 3-2 82/73,
  3-4 electric 73/68, 3-3 chains 68/67; lives lost 15, 12, 85, 13, 2, 52, 35 and 9. Those seeds
  are spent.
- Earlier four-net player `checkpoints/dkongjr_level2_best.pt`: final test 662000-662099 gave
  level 1 100 of 100, level 2 85 of 100 (mark 70; practice 661000-661099 gave 82), level 3 0; mean
  score 26,237. Springboard reached/cleared 85/85 (11 lives lost), level 2 jungle 100/85 (87),
  level 2 chains 85/85 (3), level 3 jungle 85/66, electric 66 reached and 168 lives lost to time.
  Those seeds are spent.
- Springboard rules (`dkongjr_spring_route`, `dkongjr_spring_rules`) and view `jr_springboard`
  (119 values, fixture pinned): the rules follow fixed platform and rope courses, then weigh ways
  over vines and the top floor against birds and eggs. Direct starts with three lives: rules
  200/200 with 17 lives lost on 642000-642199; rules and net `dkongjr_springboard.pt` both 200/200
  with 24 lives lost on 647000-647199 (net also 200/200 with 18 lost on 646000-646199).
- Springboard from level 4 on (`jr_springboard_later`, 119 values): platform ends 111/122 and
  first rope 64/99 instead of 96/128 and 58/106, with the slide shifted one frame. Birds come
  from the game's code: bonus timer wrap every 60 frames sets the spawn flag 0x6396; the counter
  0x6AA4 increments each frame capped at 0x70; the first free slot is filled only if the counter
  exceeds the level threshold (44 on level 4), otherwise the flag is spent. The rope is taken by
  a step left to its left side, then waiting for x <= 59. The start floor launches only from x
  48-50 (rules walk to 47, let the last pixel carry them to 48). For this level's terrain the fall
  hit box uses both-sides reach and the vine hang range ends two pixels higher. Direct starts:
  rules 13/20 with 28 lives lost on 474000-474019; recorded 300 games on 670000-670299 (rules
  cleared 177); net `dkongjr_springboard_later.pt` 66/100 on practice 671000-671099 (164 lives
  lost) and 68/100 on final test 672000-672099 (mark 55, 152 lives lost), held-out loss best at
  update 9500 (0.0423, 98.7%). The level 2 fixture and values are unchanged.
- Later chains rules (`dkongjr_later_chains.later_way`, `dkongjr_later_view`, 221 values, fixture
  pinned): level 1's `plain_walk` clears 0 of 20 on level 2's chains; the new rules reckon every
  way over 240 frames backwards against birds, snapjaws and sparks. Direct starts with three lives:
  rules 200/200 with 13 lives lost on 652000-652199; net `dkongjr_later_chains.pt` 165/165 with 3
  lives lost on 656000-656164. Shared look-ahead code is in `dkongjr_rules`.
- Electric screen rules (`dkongjr_electric_route`, `dkongjr_electric_rules`) and view
  `jr_electric` (162 values, fixture pinned): five sparks follow fixed rectangles (slot 0 speed 2,
  slot 1 speed 1 on level 3 and 2 on level 4+, the rest 1); three blue sparks drop from the top
  beam at gaps 179/147/99 with even odds and forced at 67, and slots 8 and 9 enter later as blue
  sparks. The rules use a generous reach around Junior to cover the 4-frame look spacing; direct
  starts with three lives cleared 50/50 with 18 lives lost on 663000-663049, and net
  `dkongjr_electric.pt` cleared 50/50 with 21 lives lost on 665000-665049. Recorded on
  664000-664299; held-out 664280-664299; held-out loss best at update 8000 (0.0829, 97.5%).
- Level 1's two nets are the same as before: final test 600000-600099 gave 100 of 100 (mark 95)
  and practice 630000-630199 gave 196 of 200. The old rules comparisons: jungle net 199 and 35
  lives lost against rules 200 and 32 (619000-619199); chains net 199 and 28 against rules 200 and
  28 (626000-626199); jungle rules 199 of 200 (615000-615199). One training run for each kept net.
- `obs_mode="jr_jungle"` (96), `"jr_chains"` (200), `"jr_springboard"` (119),
  `"jr_later_chains"` (221), `"jr_electric"` (162) and `"jr_springboard_later"` (119); new values
  only as a part at the end. Joined with `+`, where two views are in play the later one in
  `JR_SCREENS` gets the turn, so `jr_later_chains` plays level 2+'s chains and `jr_chains` plays
  level 1's; `jr_electric` is fifth and `jr_springboard_later` last, so older joined checkpoints
  keep their turns. The jungle view holds the rules' worth of every move and costs about 25 ms a
  state. Not on screen: `junior_wait`, `difficulty`, level, springboard clocks, bird rows, and
  blue sparks' active state while off screen; left out of all views: the random number and
  snapjaws' turns.
- `on_springboard` is true on any level; `JR_SCREENS["jr_springboard"].in_play` is level 2 only
  and `JR_SCREENS["jr_springboard_later"].in_play` is level 4 and up. Old five-net checkpoints
  therefore stand still on level 4 springboard, as before.
- To add a screen: a route module with who is in play and the reward, rules to copy, a view that
  is all zeros off its screen, one line at the end of `dkongjr_views.JR_SCREENS` and one in
  `SCREENS` of `record_plain.py`. `pretrain.py --jr-screen`, `join_nets.py --jr` and the env then
  take it. `pretrain.py` also loads a saved `<view>.npy` in each game folder if present, so a slow
  view can be cached; the level 4 springboard cache script is scratch only.
- `dkongjr_jungle_planner` (`plan_games.py --game dkongjr`) searches in MAME and taught nothing. A planner for the chains was
  taken out again, as only its tests used it (`dkongjr_chains_planner.py`, last in commit 0a745ca): on 621000-621029 it cleared 30 of
  30 and lost 2 lives without the luck and 3 with it, `plain_walk` 30 and 2. `Terrain.place` gives no place while `junior_falling` is still set at a floor's height; the rules get
  round it, the jungle planner does not.
- Known fault, left in because `jr_chains` and `plain_walk` give these values and the chains net was trained on them: for the
  bird that turns at Junior's height (slot 4 on level 1) `bird_way` takes its rows from Junior's y now, also once it has
  left its first row. Going down from the first or the second row it is forecast to turn up to 32 px too high or low, and on
  its last row it drifts up or down; along the second row it is right. Seen on made-up states only: how often it
  mattered in games was not measured. Do not mend it without training again.
- `dkongjr_start.start_at(env, level, screen)` works as Donkey Kong's does. The chains reached by playing cost 0.161 lives a game
  against 0.140 from `start_at` (standard error 0.042).
- Scripts, rules set beforehand, recorded games and results are in the local gitignored `data/` folder:
  `tools/level1.py` played practice and the final test, `RULES.md` and `REPORT.md` have the rest.
- Seeds spent: 600000-600099, 615000-615199, 619000-619199, 621000-621029, 626000-626199,
  630000-630199, 660000-660001 (smoke), 661000-661099 (practice), 662000-662099 (final test),
  642000-642199, 646000-646199, 647000-647199, 652000-652199, 656000-656164 (screen direct
  tests), 668000-668099 (level 3 final), 671000-671099 (level 4 springboard practice),
  672000-672099 (level 4 springboard final), 673000-673099 (level 4 full final), 674000-674019
  (level 4 smoke), 474000-474019 (level 4 springboard development). Used to build or choose:
  614000-614107, 618000-618199, 620000-620503, 625000-625199, 643000-643399 and 653000-653299
  (recorded), 640000-640483 (early springboard tests), 663000-663049 (electric rules direct),
  664000-664299 (electric recorded), 665000-665049 (electric net direct), 666000-666001 (smoke),
  667000-667099 (level 3 practice), 670000-670299 (level 4 springboard recorded). Tries:
  629900-629999, 631000-631020.

- `games/dkongjr.toml` holds the RAM map, read out of the game's Z80 code. Score, level and
  bonus matched the digits on the screen in all 1,967 sampled frames from five starts, on all
  four screens. Snapjaws, platforms, ropes, keys and fruit always matched the sprites. Junior
  was off in 53 of 3,921 samples (1 to 3 px in the ones looked at), birds in 14 of 4,775, eggs
  in 39 of 461 and what Mario releases in 8 of 8,179. `bird_spawn_counter` (0x6AA4) and
  `bird_spawn_flag` (0x6396) were added Dec 31, 2026 for the level 4 springboard; old recorded
  states lack them and `Rules.worths` reads missing fields as 0.
- `screen` is 1 springboard, 2 jungle, 3 chains, 4 electric. Level 1 is jungle, chains; level 2
  jungle, springboard, chains; level 3 jungle, electric, chains; from level 4 all four.
  `level` goes up only after the chains, so `level_clear_bonus` pays only there.
- For the RAM map only the jungle was cleared in play at first. The other screens were reached by
  writing the screen and level into RAM, and their endings by writing Junior's place or
  `keys_left`. The nets have since cleared the chains, the springboard and the chains of level 2 in
  play. The jungle, springboard and electric screens end at the key at the top, the chains when
  `keys_left` is 0.
- A jump lasts 42 frames, rises 14 px and cannot be steered. A drop of 24 px or more kills. In
  60 frames he climbs 16 px on one vine and 33 px holding two; in 24 frames he slides 33 px on
  one and 12 px on two.
- `release_*` is used only on the jungle and electric screens; on the other two it holds copies
  of the eggs. Unused `fruit_*` slots keep old values.
- Kill screen: at level 22 the one-byte bonus sum wraps and gives 4. With the level written to
  22 the jungle bonus ran out after 713 frames and Junior died at 872; on level 1 the net's quickest
  jungle took 1,732 frames to the start of the chains. The other three screens of level 22 were not tried.
- The random number (0x6018) adds up a count of idle loops, as in Donkey Kong. The same seeds in
  the same order repeat exactly in a new process (4 of 4 games), but a seed played again after
  a reset does not, so results depend on `--workers`.
- Save and load replay exactly on all four screens (2,400 steps) only with the same input held
  for one frame before every load.
- The random policy scored 0 in all 20 games (seeds 50000-50019) and cleared no screen.

## Frogger (environment, planner and a trained copy)

- `games/frogger.toml` holds the RAM map, read out of the game's own Z80 code and checked
  against the screen in one planned game of 12,384 frames, levels 1 to 5. Levels 6, 15 to 17
  and 255, the bays and every hit box were checked by writing to RAM.
- The score is stored in tens and the spare frogs read 0 while the last one plays, so `score`
  and `lives` are sums.
- A hop is 16 pixels and takes 10 frames. Holding the stick hops once; the same direction needs
  a release after the landing. Use `frame_skip=5`: a hop is then the direction plus one step of
  anything else. With 4 it takes three steps.
- MAME draws the picture three times too wide (768x224, upright 224x768). The 84x84 view hides
  it; for a screenshot take every third row.
- `lives` drops about 95 frames after a frog dies, 200 for the last one, and the death penalty
  comes then. `dying` marks the hit.
- Five frogs home clear the level. Each has 60 units of 32 frames. Five lane layouts repeat.
  Crocodiles come from level 2, snakes and the otter from level 3, a second snake from level 6.
- No kill screen: with the level written into RAM the planner played 253 to 255, 0 and on to 4, and
  14 to 19. The score goes from 99,990 to 0. The code reads the level only for the changes at levels
  2, 3, 5 and 6, odd or even, and the chance of a snake or otter, `(level * 8 + 128) % 256` in 256:
  highest at 15, 0 at 16, and round again every 32 levels. Otter out on written levels (6,000 frames
  each): 96% on 15, 9% on 16, 52% on 31, 85% on 47, 1% on 48. The lane speeds are a list of ten sets
  that runs on by time.
- Levels 1 and 2 have no luck in them. The random numbers for snakes and the otter start the
  same after every boot. The same seed plays the same game after a reset and in a new process.
- Save and load replay exactly (3,000 of 3,000 steps) if the same input is held on the frame
  before the load; with another input there, 2 of 11 replays differed.
- The random policy scored 19.5 ± 2.1 over 20 games (seeds 50000-50019). All 60 frogs died on
  the road.
- `KillscreenEnv(until_ready=True)` repeats noop steps after the action until the `[[ready]]`
  conditions of the game file hold, and `env.step_states` has the state after each. Use it with
  `frame_skip=5`. On the frame a hop ends RAM does not show whether the stick is still held (a
  sticky action), and that direction then does nothing until it is let go. So the view and the
  planner also take the action the env played last. `max_episode_steps` counts decisions.
  Pressing the direction the stick still holds makes a step of 10 frames, not 5: the hop field
  shows 9 after the first 5, which is not ready. The planner's table counts 5 for it.
- Under a filled bay the game does not read the stick, so a press there is not spent: `held_*`
  stays 0, and if the stick is still held when the river carries the frog out, it hops. The
  view's "can hop" value is 0 only when the last action was that direction and its `held_*` is
  set, and `Table.options` takes that flag as `read`. Before it did, the planner scored a press
  there like waiting and the first copy learned to press: while round 1 was recorded, 37 of its 288
  lost frogs hopped into the bank.
- A press still unread when its step ends is the last action for certain, as that step has no noop
  after it, and `Table._hops` scores it so. This was mended in review, after the agent was trained:
  the recorded scores have such a press that would hop into the bank at about 0.94 of waiting, where
  it is now 0.75, and were not worked out again. On seeds 64000-64019 to the end of level 4 the
  planner cleared 20 of 20 games and lost 2 frogs three times over: before either change, with
  `read` (4 games played differently) and with this one (6 more did, all with levels 1 to 3
  cleared at the same steps).
- `killscreen.frogger_route.Forecast` gives the lanes, dives, bays and hits for the frames after a
  state. In 4 planned games (34,000 frames, levels 1 to 4) the lanes and dives were right in all
  641 looks 600 frames ahead, and all 1,538 hops ended as forecast. Snakes and the otter are
  forecast from when they appear, with a margin. 120 frames later the marked zone covered the
  otter in 285 of 302 looks, a snake on the strip in 304 of 328 and one on a log in 88 of 102
  (one recorded game, the one the rules were worked out on).
  By the code the lane speeds also change within a level now and then; none did in these games.
- Snakes move every 4 frames, from level 6 every 8. `otter_left` was named `otter_right` before:
  its flag is the other way round from the snakes'.
- `obs_mode="frogger"` (`killscreen.frogger_view`, 183 values) is made from one state and the last
  action, so `states.npy` and `held.npy` are enough to make it again (the same in all 1,794 rows
  of 2 games). `held.npy` holds action numbers; `observe` takes the name, and a number would read
  as nothing held. It is zeros while no frog is
  in play and takes about 2 ms, most of it for the hops. Checkpoints depend on the meaning and
  order of its values.
- The view holds no luck still to come. It looks 90 frames ahead by fixed rules and reads none of
  the random numbers, the countdowns or `bay_next`; a snake or otter is in it only once it is on
  the board. It does hold what the screen does not show exactly: the lanes' wait counters, the dive
  clocks, a log snake's turn (by rule, with a margin) and a bay crocodile left unseen after a death.
- `killscreen.frogger_planner` needs no save states. It works back from 640 frames ahead to the
  chance of getting home for every fifth frame, row and x. A new snake or otter redoes only the
  next 160 frames. A new frog whose clock is fuller than the table's gets a new table (commit 81603ad,
  Dec 23 07:09). The first agent's games, the 48 planner games to level 15 and rounds 1 and 2 for level 15 were
  recorded before that commit; how many of their scores it would change was not looked at. A game to the end
  of level 5 takes 59 to 92 s of CPU without MAME's.
- `plan_games.py --game frogger` stops at the end of level 4 (`--stop-after-level`) and writes
  `{actions,held,scores,states,keys}.npy`, one row per decision. `actions` is the planner's
  choice, `held` the action the env really played before it, and `scores` the chance of getting
  home after each action (NaN where there is no such hop). The 100 games in
  `data/frogger_plans` (seeds 65000-65099, 85,536 rows) took 75 minutes with two workers on a
  busy machine.
- Seeds: 64000-64019 were used to find the planner's faults and 65000-65099 are the recorded
  games. 66000-66099 (first agent) and 78000-78099 (level 15) were the final tests (Dec 23, 2026): do not
  use them again. 68300-68339 are the
  whole games below. 68000-68099 chose between copies, 68100-68299 gave the practice numbers in `docs/games/frogger.md`, and 251000-253099
  are the correction rounds.
- Step length goes with the view: `env.VIEW_TIMING` lists those that do not take plain steps of 4
  frames, and `plan_games.py`, `pretrain.py` and `train_ppo.py` read it. Checkpoints store
  `frame_skip` and `until_ready`, `eval.env_settings` turns them into env arguments, and one without
  `until_ready` plays as it always did. A new view with its own step only needs a line there.
- Known result (Dec 23, 2026): `checkpoints/frogger/ahead.pt` (view `frogger_ahead`; kept as
  `checkpoints/frogger_ahead_best.pt` locally) cleared level 15 in 70 of 100 games on seeds
  78000-78099 (mark set beforehand: 50), run once, stopped after level 15, `--record`. Levels 1 to 9 in 100, 10 in
  88, 14 in 86; score 58,631; 203 frogs lost: 92 on level 10, 53 on 15, 21 on 5 (the fifth lane layout) and 37
  on the other twelve. 16 games ended on level 15 and 12 on 10. Never call level 15 the furthest it can get: the
  games stop there. Seed 990060, played to game over, ended on level 15 with 61,030.
- The first copy is `checkpoints/frogger/copy.pt`: the planner's games and three correction rounds
  (seeds 251000-251099, 252000-252099, 253000-253099; `--policy-share 0.8`), 10,000 updates of 1,024,
  lr 1e-3, weight decay 0.01, 22 whole games held out. The top-row scores of the planner's games
  and of round 1 were worked out again after the planner was mended
  (`data/tools/frogger_train/rescore.py`).
- Its final test, stopped after level 4: levels 1 to 3 cleared in 100 of 100, level 4 in 99, 36 frogs lost
  (marks set beforehand: 60 for level 1, 30 for level 2). The file is also
  `checkpoints/frogger_best.pt`.
- Its whole games (seeds 68300-68339, none cut): 35 of 40 end on level 5, best 10, mean score 19,265.
  Of 124 frogs lost, 98 were on level 5. Its recordings stop after level 4, so
  it never saw the fifth lane layout. Started on written levels, 10 games each, it cleared 5,
  10 and 15 in 8, 6 and 5, and every other level from 4 to 14 in all 10. With the second set of lane
  speeds too, which 35 of the 39 games that got there had, it cleared level 5 in 0, 6 in 10 and 9 in
  9. The planner cleared level 5 in 20 of 20.
- Level 15 is where the tests stop (snakes and the otter are most frequent there). The first copy for it is
  `checkpoints/frogger/level15.pt`: all the games above, 48 planner games to the end of level 15 (seeds
  254000-254047) and three correction rounds (255000-255035, 256000-256034, 257000-257035;
  `--policy-share 0.8 --keep-lives --stop-after-level 15`), 20,000 updates of 1,024. On 76000-76099, which
  chose it, it clears level 15 in 42 of 100; on 77000-77099 in 46, level 10 in 64, level 5 in 97. Level 4
  on 68000-68099: 100.
- `ahead.pt` learned from the same 555 games and
  settings as `level15.pt`, 20,000 updates from scratch, `--seed 2`, no new recordings. Practice: level 15 in 39
  of 50 on 74000-74049, which chose it (seed 1: 38, `level15.pt`: 24), and in 145 of 200 on 75000-75199, level 10
  in 167, level 5 in 199, level 4 in 200.
- Level 4 on 68000-68099, just before its final test: 100 of 100, 13 frogs lost. Not done, to save time and not
  because of a result: `level15.pt` on 75000-75199, and a correction round with the new view.
- Lane speeds: a set is loaded from a list (ROM 0x1801-0x1840, index at 0x81B3) each time a counter of
  frames with the first car at x 0 runs out. Sets carry on across levels, so late levels come with
  sets 0 to 4 depending on how the game went. Play on from level 1 to record them; do not write the level in.
- Two thirds of `level15.pt`'s lost frogs fell on levels 5, 10 and 15 (the fifth layout). Most big mistakes there are hops
  the `frogger` view calls safe to land but with a bad way on, which only `frogger_ahead` shows.
- `obs_mode="frogger_ahead"` (`killscreen.frogger_ahead`, 193 values) is the `frogger` view and ten values: what
  noop, up, down, left and right are worth 100 frames on (0 where there is no such hop), then how far each is
  off the best, in tenths of a chance and at most 1. It is the planner's table with a short look and the same
  rules, so no luck to come is in it. In 1,497 rows of 2 recorded games it was within 0.02 of
  `Table(state, 0.25, 100)` in all but 1. Like the table it counts a quarter of the actions as stuck, whatever
  the env is given. A row of recorded games takes about 7.8 ms of
  CPU on a busy machine, 5.9 in the median, 27 at the 99th percentile.
- `Ahead` keeps where hops end from one state to the next while `_found` says the lanes run as forecast. That
  must never change a value: a new `Ahead` gave the same in all 1,497 rows, and a test holds it. What it keeps
  is 18 MB per env and does not grow. `tests/fixtures/frogger_ahead.npz` pins the view to the last bit on
  made-up states. `_found`
  compares the lanes, speeds, clocks, filled bays and river crocodile, so anything new that `Forecast` depends on must go
  in there too. Bites are worked out anew for every state.
- On recorded games of older copies, at 2% false alarms, the new values flagged a bad move two or more decisions
  before the loss for 81 of 89 lost frogs, the old view for 61 (seeds that chose nothing). The planner's scores
  picked those frogs, and the values are a short planner, so only play shows what they are worth.
- `--score-temperature` is in chances to get home for Frogger. Half the planner's choices are closer than
  0.0002, so accuracy says little; judge a copy by play. 0.001 and 0.0001 did equally well after
  round 1 (79 and 87 frogs lost in 100 games).
- Known gaps, left alone: pressing the direction still held takes 10 frames and the planner
  counts 5 (81 presses in round 3, not looked at one by one), and in round 3 the last move
  of 7 of the frogs lost to snakes was a wait the view called safe for the next 5 frames.

## Centipede (environment only, nothing trained)

- `games/centiped.toml` was checked against the screen in 8,134 frames of 33 games, up to wave
  11: score digits, reserve shooters (3 frames differed, not looked into), mushroom tiles and
  the place of every enemy. In about 6 million tiles that RAM calls empty, 46 showed something
  no known object explained. Leads were the public disassembly at 6502disassembly.com and the
  MAME driver.
- It is played with the trackball. Positive X is left and positive Y is down, half a pixel per
  count. 7 counts a frame work both ways, 8 only in one direction, 12 goes backwards. The
  set also reads a joystick, which takes about 6 frames to get up to speed, so it is not used.
- `x` grows to the left and `y` grows up: screen x is about 247 - x, screen y about 252 - y.
- The game keeps no wave number. `level` is a `[counters]` entry: how often `segments_left` has
  reached 0. It lives in the env, so a planner that calls `load_state` on the bridge has to watch
  `segments_left` itself.
- `lives` drops when the next life starts, 28 to 86 steps after the explosion begins.
- Fleas come from wave 2, scorpions from wave 4, and a life is added every 12,000 points. The
  centipede gets one piece shorter every two waves; by the program every wave from 40,000
  points, and after 1 it starts again at 12, so there is no kill screen in the program. The
  furthest a game got was wave 17.
- Random numbers come from the POKEY sound chip, which runs on with the CPU clock, so moving
  for one frame changes what comes later. A save state replays exactly only with the same
  inputs (102 replays of 75 steps did).
- The mushrooms are laid out when the game begins, so the start delay is spent before the start
  press: 60 seeds gave 37 different fields.
- A reset does not put the sound chip back. The same seed after a reset is often a different
  game (2 of 3 repeats differed); the same seeds in the same order in a new process repeat exactly
  (6 of 6).
- `pixels+ram` divides signed speeds by 255, so -1 shows as 1.0. `recordings.py` does not know
  axes, so it cannot import Centipede recordings.
- The random policy scored 3,239 ± 295 over 20 games and cleared the first wave in 4.

## Ms. Pac-Man (environment only, nothing trained)

- `games/mspacman.toml` is Pac-Man's map checked again on this set, plus the fruit and the
  directions of the player and the ghosts. Score equalled the digits on the screen in all
  25,424 frames of two whole games, which ended on levels 4 and 3. Of 65,706 looks at a ghost,
  49 showed eyes where RAM said alive, and `<ghost>_dir` missed the movement in 43 of 64,789.
  Later levels were reached by setting the dot count.
- The mazes have 224, 244, 242 and 238 dots and energizers: levels 1-2, 3-5, 6-9, 10-13, then
  the third and fourth by turns, four levels each. `dots_remaining` looks its total up by level.
- `MazeView` builds itself again when a board with dots shows floor where it had none. The maze,
  text and planner code is Pac-Man's; none of them knows the fruit.
- Random: where Blinky and Pinky go in the first seconds of each life, and which fruit comes
  from level 8. Pressing start 1 to 7 frames later gave seven other ghost paths. The same
  seeds in the same order in a new process repeat exactly (7 of 7), but a seed played again
  after a reset often does not; the cause was not found.
- Loading a state is exact (10 of 10 saves). As on Pac-Man, a load runs one frame.
- The machine restarts some time after level 133, on level 134 in most runs and 137 in one.
  This was only reached by setting the dot count. Its memory test then fills RAM with nonsense,
  and the step that sees `game_state` leave 3 has already read some (a score of 120,906 or
  131,007 in 12 of 12 runs, at `frame_skip` 1, 3 and 4). `[[broken]]` throws that step away,
  so the episode ends with the score and level of the step before and no reward (checked in 4
  restarts, at `frame_skip` 4, 3 and 1). `game_state` stayed 3 in 10 whole games, two of them
  through 20 cleared levels and the intermissions.
- `checkpoints/teach/maze3.pt` (Pac-Man's planner copy, no training here) on seeds 63000-63019,
  sticky 0.25, start delay 0-30, `--workers 1`: score 6,504 ± 428, level 1 cleared in 20 of 20,
  14 with two or more lives, level 2 in 10, one game to level 5. The random policy scored
  653 ± 52 (seeds 50000-50019) and cleared no level.

## Pac-Man kill screen (December 26, 2026)

- `start_at` first wrote only the level byte and the dot counter, so the difficulty pointer at
  0x4E0A advanced one entry per jump and every "level 21" test played level 2 difficulty
  (Pac-Man 90%, ghosts 85%, 5 seconds blue, Elroy 30/15). The normal difficulty table is at
  0x0068; its last entry 0x14 is shared by levels 21 and up. `level_writes` now sets the pointer
  one entry before the target (0x0067 for level 1) and `MOST_FRAMES` waits through the
  intermissions after levels 2, 5, 9, 13 and 17. `tests/test_pacman_start.py` checks the
  pointer and blue time at levels 1, 2, 3, 21 and 22.
- With the real difficulty, the planner (sticky 0, delay 0) found a 0-death per-frame route for
  each level 1 to 20 and a repeating route for level 21. Replaying them from boot reaches level
  256 with 0 deaths, 4 lives and score 668,800; the board has 121 dot tiles and 2 energizers.
  `scripts/pacman_routes.py` records and replays routes; route files stay in gitignored
  `data/routes/` (never commit them). The run is sticky 0, delay 0, scripted, not a learned
  policy.
- Sticky 0.25 at the real level 21: the planner clears 23 of 42 games with 2.12 deaths a board;
  a copy of 64 planner games clears 6 of 100 boards; 1M steps of PPO with near-deaths raises it
  to 15 of 100 (2.82 lives lost). A route copy (4-frame or 60 Hz) and a nearest-neighbour route
  lookup clear 0 of 100; a planner with the route's tile path as a candidate clears 1 of 1 with
  2 deaths. A correction round of 64 games (PPO policy 80%, planner labelling) made the copy
  worse: 10 of 100 boards. `maze_turns_plus` appends the last action played, exact ghost
  positions/states/frightened, raw clocks, dots, level, lives, Elroy flags and ghost-house
  release counters; its route copy still clears 0 of 100, a planner copy with it clears 5 of
  100, and 1M PPO steps reach 15 of 100, the same as `maze_turns`. `maze_turns_fake` adds
  eight out-and-back head-fake values; its copy clears 3 of 100 boards and 1M PPO steps reach
  16 of 100, within noise of `maze_turns`. A sticky-actions curriculum from the `maze_turns`
  PPO net (1M steps at sticky 0.15 with near-deaths, best at 600k steps) raised level-21
  boards cleared at sticky 0.25 from 15 to 35 of 100 (lives lost 2.61), at sticky 0.20 from 17
  to 45, and clears 47 at sticky 0.15. Continuing from that checkpoint at 0.20 or 0.25 made
  the 0.25 result worse (17 and 24). The `maze_turns` view's runs never turn back later, so it
  cannot value the head fakes the 1982 books use; recovery from sticky missed turns is still
  the open problem.
- The 1982 books (*How to Win at Pac-Man*, *Break a Million at Pac-Man*, Ken Uston's *Mastering
  Pac-Man*) and the Pac-Man Dossier teach memorized patterns for boards 1-20 and one 9-Key/P5
  pattern for boards 21 and up, with cornering, head fakes, zigzags and tunnel trips. The
  Dossier also documents Cruise Elroy, the ghost-house dot counters, Pinky/Inky's upward-target
  bug, the no-up zones and the 256th-level fruit-counter overflow.

## Headless Pac-Man simulator (December 27-28, 2026)

- `sim/` is a clean-room Rust rules engine for Pac-Man: `core` (rules, level parameters,
  fruit, death/clear timing, sprites), `search` (rollout search), `py` (PyO3 module
  `killscreen_sim`), `cli` (`killscreen-sim`) and `validation` (MAME comparison harness).
  Read `sim/CLEAN_ROOM.md` before changing it: all Rust is written fresh, no ROM code or
  disassembly copied, no real board/trace/route/recording/artwork committed, tests use
  synthetic boards only. `sim/NOTICE` keeps the clean-room notice with the crate.
- Real runtime data is never committed: board JSON (`data/sim/board_l21.json`, extracted from
  a live level-21 MAME session with `sim/validation/validate.py extract`), MAME traces
  (`data/sim/traces/`), per-level simulator route folders (`data/plans/sim_routes/L1..L20`
  from `generate_sim_routes.py`; level 21 uses `data/plans/routes_frames_plus/L21`), and the
  runtime frightened-turn table (`/tmp/rng_cand.npy`, passed with `--random-directions`).
  Exact frightened turns need that table; without it the sim uses a deterministic fallback.
- Build and test: `cargo test --manifest-path sim/Cargo.toml --workspace`, then
  `cd sim/py && ../../.venv/bin/maturin develop`, then
  `PYTHONPATH=src .venv/bin/python -m pytest sim/py/tests sim/validation -q`. CI must install
  Rust and build the Python extension before pytest. `sim/py/tests` skips without the module.
- Python stack: `killscreen.sim_env.SimPacmanEnv` (same maze views and info fields as
  `KillscreenEnv`, sticky actions, start delay, practice starts, save/load states in a temp
  dir), `killscreen.sim_lives.SimPacmanLives` (same DOTS/CLEARED/LOST reward as
  `PacmanLives`, ends an episode at a level clear because the sim does not start the next
  board), `killscreen.sim_planner.SimRoutePlanner` (Python rollouts),
  `killscreen.sim_planner_rust.RustRoutePlanner` (Rust rollouts with shared random masks,
  danger retries and endgame rechecks), and `killscreen.sim_fullgame` (multi-level harness,
  `--chain-start-level` / `--chain-stop-level`).
- Training and evaluation scripts: `scripts/train_sim_ppo.py` (`--levels` and
  `--level-weights` mix fresh episodes across levels; checkpoints use the same metadata as
  MAME Pac-Man checkpoints), `scripts/record_sim_dagger.py` (planner labels, `--policy-share`,
  `--planner rust`), `scripts/train_sim_dagger.py` (`--mask` selects agreement/policy/near-death
  rows, optional KL to base), `scripts/eval_sim_levels.py`, `scripts/eval_mame_levels.py`
  (per-level MAME eval) and `scripts/compare_sim_mame.py` (per-seed comparison JSON).
  Outputs stay under gitignored `runs/` or `data/`.
- Validation (Dec 27-28): full deterministic route reaches level 256, 0 deaths, 4 lives,
  score 668,800, matching MAME. All 21 route traces (L1 to L21), fruit, death, random traces
  match 100% on all 43 fields; all 21 level-21 policy traces match 100%; 100/100 level-21
  policy seeds match MAME on clears/steps/score and 30 lower-level policy seeds match per
  seed with the runtime table. Closed-loop Rust planner vs MAME clears 35/35 across levels 1,
  2, 5, 10, 15, 20, 21; chain 20 to 22 matches 17,778/17,778 states; chain 1 to 10 clears
  20/20 levels in two seeds with mismatches only in intermission substates.
- Simulator results: Rust planner at level 21 clears 100/100 boards, 79/100 zero-death, 0.22
  lives lost per board. Best learned policy remains 35/100 level-21 clears, 2.61 lives lost;
  a mixed-level checkpoint improves lower levels but regresses level 21.
- Known gaps: intermission cutscene actor positions/timers are not frame-exact (live play and
  transitions match); MAME continues attract-mode animation after game over while the sim
  stops at the final game state; exact frightened turns need the runtime table; the sim stops
  after a level clear instead of starting the next board.
- Seeds used by this work are listed in the local gitignored `data/` results and
  `sim/validation/README.md`; do not reuse spent test seeds.

## Results site

- GitHub Pages serves `docs/` on master at https://brianleach.github.io/killscreen/. It is
  plain HTML with no build step: `index.html` is the home page, each game has its own page
  (such as `pac-man.html`), `style.css` and `menu.js` are shared and pictures are PNG
  files in `docs/img/` at the game's own size. Keep the numbers in step with the
  write-ups in `docs/games/` and the results table in the README, on the home page's cards too.
- To add a game: copy `qbert.html` to a new page and change its title, descriptions and
  text; add one card to "The games" in `index.html` and name the game in that page's
  `description`; add one link to the "Games" menu in the header. There is no shared header file,
  so paste that same line into every page, with `aria-current="page"` only on the page's own.
  A game page also names its game in the menu's `<summary>`.
  A picture takes its shape from its `width` and `height`. On phones a results table drops its
  header row, so every cell but the first in a row needs its column name in `data-l`.
- The menu is a `<details>` that works without scripts. `menu.js` only closes it on Escape,
  on a press or Tab elsewhere, and on leaving the page.
- Links between pages are relative, because the site lives under `/killscreen/`. Keep the
  `pac-man` and `donkey-kong` ids on the home page's cards: old links point to them.
- `tests/test_site.py` checks links, anchors, pictures and their sizes, alt text, heading
  order, column names, the menu on every page, that it names each game as its page's
  heading does, and that each game has a card.

## Pac-Man sticky-actions kill screen (December 28, 2026)

- Milestone closed December 28, 2026: the planner reached the kill screen under sticky
  actions 0.25 and the result was validated in live MAME. Pac-Man training here is finished;
  do not start new DAgger/PPO runs unless the project is reopened.
- Early-turn buffering: when Pac-Man's current direction can move and the path's next turn
  direction is blocked at the current tile and every tile before the turn tile, the planner
  requests the turn direction early. Once the action becomes that direction, sticky repeats
  are harmless. The Python planner (`_first_move`/`_early_action`) and Rust path rollouts
  (`early_path_action`) both use it. Skip it when the current direction is blocked at a wall
  (checked with `pacman_dir`, added to `SimPacmanEnv` state) or Pac-Man freezes.
- With fixed early-turn, default adaptive planner on level 21 sticky 0.25: seeds
  760000-760099 gave 100/100 clears, 99 zero-death, 0.01 lives lost/board, mean 822 steps.
  Common-random + always 24 trials gave 100/100 zero-death clears, mean 841 steps.
- Full 235-board sticky-0.25 simulation from level 21 seed 760200 reached level 256 with
  1 death, 3 lives left, score 656,000 (201,265 steps, 631 s with 16 threads). Seed 760203
  reached level 256 with 2 deaths; seed 760202 failed at level 216 after 3 deaths, so the
  run is not guaranteed on every seed. Full boot seed 760201 reached level 256 with 3
  deaths, 1 life left, score 699,500.
- Live MAME level-21 seeds 720000-720004 matched 4,088/4,088 states, 5/5 zero-death clears.
  Live MAME chain levels 21-255 seed 760200 cleared all 235 boards exactly and reached level
  256 with 1 death (level 161), score 656,000; 201,296/201,297 states matched, the mismatch
  at step 31 of the level-256 kill screen. Full boot seed 760201 with extracted
  `kill_screen_tiles` and `--continue-on-mismatch` cleared levels 1-255 with live play exact
  outside intermission substates 32-36, matched the simulator's 699,500 score and 1 life at
  level 256, then diverged after 30 states of continued kill-screen play (the same gap).
- Rust-planner DAgger rounds (16 games seeds 736100-736115 and 32 games 736200-736231) and
  fine-tunes did not reliably improve `pac21_sticky_best.pt`. A 500k-step PPO run
  (`runs/pac21_rust_ppo_500k/step_0499712.pt`) got 24/80 clears vs base 18/80 on simulator
  seeds 737000-737079 and 8/20 vs 5/20 on MAME seeds 738010-738029, but the fresh simulator
  block showed no gain and the MAME difference is within noise. No confirmed learned-policy
  improvement. Rollout batches also have an optional `threads` setting.

## Layout

- `src/killscreen/` - Python package (MAME bridge, game loader, env, text obs,
  maze and Donkey Kong barrel and rivet views, planners, distill, eval, PPO, simulator env
  and planners)
- `sim/` - clean-room Rust Pac-Man rules engine, PyO3 bindings, CLI and MAME validation
  harness (see `docs/simulator.md`)
- `games/` - per-game TOML definitions
- `scripts/` - CLI entrypoints (smoke, bench, reward check, train, eval, gate, export,
  gameplay eval, Flywheel scorer, job list, simulator PPO/DAgger/eval)
- `flywheel/` - Flywheel config for the Pac-Man distillation
- `docs/` - Flywheel integration design and proposals, plus the results site (see above)
  and the logo and favicon files that it and the README use. The README is one page; the detail is here:
  `docs/games/<game>.md` (results, how each agent was made, commands), `training.md` (training,
  evaluation, recording, job queue), `architecture.md` (diagram, randomness, throughput),
  `simulator.md` (headless Rust simulator, planners, validation), `distillation.md`,
  `limitations.md` and `adding-a-game.md`
- `reports/` - champion/candidate gate reports (tracked; small markdown)
- `tests/` - pytest suite
- `mame/` - Lua scripts loaded by MAME at startup
