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

The games: [Pac-Man](#results-pac-man), [Donkey Kong](#donkey-kong-second-game),
[Q*bert](#qbert-environment-planner-and-agent) and
[Frogger](#frogger-environment-planner-and-agent) have trained agents.
[BurgerTime](#burgertime-environment-only), [Donkey Kong Jr.](#donkey-kong-jr-environment-only),
[Centipede](#centipede-environment-only) and [Ms. Pac-Man](#ms-pac-man-environment-only) are set up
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

CI runs ruff and pytest on every pull request, without ROMs, MAME or torch. There 949 tests pass
and 133 are skipped, because they need one of those.

Train a PPO agent (needs the `train` group: torch, from AMD's gfx1151 index on
a Strix Halo box; see `pyproject.toml` for CUDA/macOS overrides):

```sh
uv sync --group train
uv run python scripts/train_ppo.py --obs-mode pixels+ram --total-timesteps 2000000
uv run python scripts/eval_policy.py --policy checkpoints/pacman_champion.pt --seeds 10000-10019 \
    --video runs/champion.mp4
```

`eval_policy.py` also prints the level-lives counts used in the Pac-Man results
(`level 1 cleared`, `with at least 2 of the starting lives left`, `clean level 1`,
`level 2 cleared`),
level 1 dots, and accepts `--workers N` to evaluate seeds in parallel. For the
100-game tests use `--sticky-action-prob 0.25 --start-delay-max-frames 30
--max-steps 30000 --workers 26`.

`--mark COUNT GAMES` saves the rest of a test that can no longer pass: no new game starts once fewer
than GAMES of the seeds can still reach COUNT. It never stops because the mark is already met.

```sh
uv run python scripts/eval_policy.py --policy checkpoints/pacman_ahead_best.pt --seeds 330000-330011 \
    --sticky-action-prob 0.25 --start-delay-max-frames 30 --max-steps 30000 --workers 3 \
    --mark clean_level1 11
```

COUNT is `level1_clears`, `two_plus_lives`, `clean_level1`, `level2_clears`, `first_screen_clears`,
`first_screen_two_plus_lives` or `first_screen_clean`. The last line then says
`STOPPED EARLY after 4 of 12 games, NOT a full result` (also under `mark` in the `--out` file), and
the numbers above it are of those games alone. Do not quote them: with `--workers`, which games were
played depends on timing. Games already being played are finished first.

`--record DIR` writes every game to `DIR/<game>_<seed>.inp`, a MAME input recording: the inputs of
the game from power-on, 55 to 115 KB for the games of about two to four minutes tried. Stock MAME
plays it back:

```sh
uv run python scripts/eval_policy.py --policy checkpoints/pacman_ahead_best.pt --seeds 990010-990011 \
    --sticky-action-prob 0.25 --start-delay-max-frames 30 --workers 2 --record data/inputs
mame pacman -rompath "$KILLSCREEN_ROM_PATH" -input_directory data/inputs \
    -playback pacman_990010.inp -exit_after_playback \
    -nvram_directory data/playback -cfg_directory data/playback -nonvram_save
```

The last line keeps your own MAME settings and saved memory out of the playback. Q*bert also needs
a blank file in place of its speech chip's ROM, on the ROM path:

```sh
mkdir -p data/blank_roms/votrsc01a
head -c 512 /dev/zero > data/blank_roms/votrsc01a/sc01a.bin
mame qbert -rompath "$KILLSCREEN_ROM_PATH;data/blank_roms" -input_directory data/inputs \
    -playback qbert_990010.inp -exit_after_playback \
    -nvram_directory data/playback -cfg_directory data/playback -nonvram_save
```

On MAME 0.289 two games each of Pac-Man, Donkey Kong, Frogger and Q*bert, played by trained agents
for up to 1,500 steps (Q*bert 300), replayed with the same state at every step. The commands above
were tried on one game of each without a window or sound (`-video none -sound none -nothrottle`), and
the score on the screen at the end was right. Keep the recordings under `data/`, which git ignores.
A file that already exists is never overwritten: the script stops before it plays.

Each recorded game gets a new MAME process and starts from power-on, because playback does not
make the soft reset that starts a game otherwise. A Donkey Kong seed therefore plays another game
than without `--record`, so do not mix the two results. The Pac-Man, Frogger and Q*bert seeds above gave the same results both ways.
Centipede is refused: its recordings do not hold the trackball moves the bridge makes.

`scripts/train_ppo.py` saves checkpoints under `checkpoints/<run>/` and runs a
champion/candidate gate after each one: the candidate replaces
`checkpoints/<game>_champion.pt` only if it beats the champion on 20 fixed held-out
seeds (primary metric: highest level reached, then mean score, then dots
eaten; for Donkey Kong, screens cleared come before the score). Every comparison
writes a side-by-side report to `reports/`.
`scripts/gate.py` runs the same comparison by hand.

`--gate-mark level1_clears 5 1000000` ends a run that is not getting there: from step 1,000,000 on,
the first gate with fewer than 5 candidate games that reach the count is the last. The checkpoint and
the gate report are saved before, `runs/<run>/train.jsonl` gets a `mark_missed` record with the reason,
and the exit code is 3. The counts are those of `eval_policy.py --mark`.

Before a run, `scripts/check_reward.py` takes the same options as `train_ppo.py` and plays the same
envs with a player that stands still, one that acts at random and one that heads for the goal:

```sh
uv run python scripts/check_reward.py --game dkong --obs-mode dkong --barrel-screen --games 10
```

It prints each one's mean return and mean return at the training `--gamma`, and fails if one of the
first two earns at least as much as the third by the second number. The third follows the shortest
way on Donkey Kong, goes to the nearest dot on Pac-Man and Ms. Pac-Man, and is the planner on Frogger
and Q*bert (with their own views). The other games have none, so there it only prints. It only prints
with `--near-deaths` too: that reward pays mostly for staying alive, and going to the nearest dot earned
-2.23 ± 0.29 over 40 episodes at 0.5 against -2.00 ± 0.21 for standing still. A verdict from few
episodes can turn with the seed, so give `--games` more when the numbers are close. `--max-steps`
(3,000) cuts long episodes; Q*bert's planner is slow, so give it fewer.

`--practice-prob 0.75` starts most training episodes from a state saved late in an
earlier game, so the agent gets more practice at finishing a board. The `[practice]`
section of the game file says when to save. The states are MAME save states, kept in
a temp directory and deleted when training ends. Gates and evaluation always play
full games.

`--life-loss-ends-return` makes the learner treat every lost life as the end of the
game, so dying costs all it could still have earned. The game itself plays on.

The agent can also start by copying recorded players. `scripts/import_recordings.py`
replays MAME input recordings (`.inp`) and saves what the agent would have seen next
to what the player did. `scripts/pretrain.py` trains a policy on that, for
`train_ppo.py --resume`. Like ROMs, recordings are bring-your-own: keep them out of
the repository, and check that each one replays to its known score.

`scripts/plan_games.py` makes examples without a human player. Its planner
(`killscreen.planner`) saves the live machine, plays about 24 paths ahead in MAME from
that state, replays the best few with fresh sticky actions, and loads the state back
before it moves. The ghosts in those tries run the game's own code. The game being
played is never rewound and the planner does not see which of its moves will stick.
It saves the maze view (below) at every step and, on the steps it planned, what each
open move was worth; `pretrain.py` then copies moves in proportion to those scores.
With `--policy`, a maze-view checkpoint plays part of each game while the planner
records what it should have done, so `pretrain.py --resume` can correct its mistakes.
Examples come from the ROM, so keep them out of the repository too.

`obs_mode="maze"` (`killscreen.features`) replaces the screen with a vector read from
RAM and the tilemap: for each direction, how far the nearest dot, energizer and ghost
are along the corridors and how much room Pac-Man can reach before a ghost does.
`obs_mode="maze_ahead"` (`killscreen.pacman_ahead`, Pac-Man only) adds how each direction
holds up when many paths are played against the ghosts' own rules, and when the ghosts will
next turn round. `obs_mode="maze_turns"` (`killscreen.pacman_turns`, Pac-Man only) has ghosts that
keep much closer to the real ones and counts the turns that sticky actions make him miss.
`train_ppo.py` and `eval_policy.py` accept all three. `obs_mode="dkong"` does the
same for Donkey Kong's first screen, `obs_mode="dkong_wide"` adds when each barrel will be over the
next ladder, `obs_mode="dkong_levels"` adds what changes on later levels,
`obs_mode="rivets"` is for the rivet screen that ends level 1, and
`obs_mode="dkong+rivets"` (or `"dkong_wide+rivets"`, `"dkong_levels+rivets"`) gives both screens (see
[Donkey Kong](#donkey-kong-second-game)). `"dkong_wide+dkong_levels+rivets"` is for three nets: level 1
barrels, later barrels and rivets. `obs_mode="elevators"` is for the elevator screen, and with
`"+elevators+rivets"` at the end that net has its turn there too. `obs_mode="conveyors"` and
`"+conveyors+elevators+rivets"` do the same for the conveyor screen. `"+later_rivets"` after any of
these gives the rivets from level 2 up to a net of their own. The best player uses them all:
`"dkong_wide+dkong_levels+conveyors+elevators+rivets+later_rivets"`.

### Heavy jobs take turns

Training, recording planner games and long evaluations each fill the machine, so start them
through `scripts/jobs.py`. It runs one heavy job at a time, in the order they were started, from
whichever worktree:

```sh
python scripts/jobs.py run --name frogger-round4 --total 100 -- \
    python scripts/plan_games.py --game frogger --seeds 254000-254099 --out data/round4
python scripts/jobs.py list            # or list --watch
```

`run` waits for its turn, passes the output on to the terminal and to a log, and exits with the
command's exit code. `--light` is for a small job that may run beside a heavy one; light jobs take
turns too. `--total` is the number of steps, updates or games in all, and gives a percent.
`list` shows what runs and waits, how far it is and for how long it has printed nothing. It reads
the last megabyte of each log, so in a longer one the games counted are only those.
`eval_policy.py` prints only at its end, so a long silence there is normal.

Ctrl-C or SIGTERM ends the job with all its processes, and so does the end of the command itself. If
`jobs.py` is killed outright, its command may run on: `list` says so, and the next job of that kind
stops what is left before it starts. A stopped job leaves its `killscreen-*` folders in `TMPDIR`.
Jobs started without `jobs.py` are not seen. The list and the logs are in `data/jobs/` of the main
checkout (`KILLSCREEN_JOBS_DIR` overrides that). Linux only. The machine's power profile stays on
balanced.

## Architecture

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
   |            "frogger_ahead" | "qbert" | "text"
   |  sticky actions, randomized start delay, frame skip
   v
killscreen.mame.MameBridge  <-- two FIFOs (lockstep) -->  mame/killscreen_bridge.lua
                                                             |
                                                             v
                                                  stock MAME 0.289
                                                  (headless, -nothrottle)

killscreen.vec.make_vector_env   N envs via AsyncVectorEnv (N MAME processes)
killscreen.ppo                   single-file CleanRL-style PPO (env-agnostic)
scripts/train_ppo.py             training + checkpoint + champion/candidate gate
scripts/check_reward.py          scripted players under a training reward, before training
scripts/save_dkong_starts.py     Donkey Kong: machine states shortly before lost lives
scripts/save_arrivals.py         Donkey Kong: machine states at the start of the rivet screen
scripts/jobs.py                  heavy jobs one at a time, and a list of them
scripts/join_nets.py             Donkey Kong: the nets of several screens as one checkpoint
scripts/eval_policy.py           eval a checkpoint or random policy, record mp4 or MAME inputs, headline level-lives counts
scripts/export_teacher.py        PPO champion -> (text state, action) rows
scripts/gameplay_eval.py         LLM plays real Pac-Man through the env
scripts/flywheel_scorer.py       Flywheel eval.metric: command scorer
flywheel/pacman.yaml             Flywheel config for LLM distillation
```

The bridge talks to MAME over two named pipes (stock MAME Lua has no sockets):
the Lua script blocks reading the request FIFO, so emulation does not advance
until Python sends a step. That gives exact lockstep, deterministic soft reset
without restarting MAME, arbitrary RAM reads, injected inputs, and raw screen
pixels (rotated upright in Python). `CLAUDE.md` has the full rationale and
verified MAME 0.289 API notes.

## Results (Pac-Man)

**Final test, December 24, 2026.** The best agent, `checkpoints/pacman_turns_best.pt`, was played once
on 100 games it had never seen (seeds 151000-151099, sticky actions 0.25, start delay 0-30), each to
game over. It cleared level 2 in **95 of 100**; the mark set beforehand was 80. It copied the planner
from the `maze_turns` view, and no reinforcement learning made it. Games that cleared each level:

| agent | games | level 1 | level 2 | level 3 | level 4 | level 5 | level 6 | level 7 | level 8 | mean score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **best agent, final test** | 100 | 100 | **95** | 76 | 66 | 40 | 22 | 5 | 0 | 14,530 ± 495 |
| best agent, practice | 300 | 300 | 272 | 221 | 205 | 124 | 63 | 22 | 9 | 14,484 ± 300 |
| December 23 agent, practice | 300 | 295 | 189 | 77 | 37 | 7 | 0 | 0 | 0 | 8,607 ± 182 |

In the final test 97 games had two or more of the starting lives left after level 1, 67 cleared it
without dying, and the best score was 26,950. The practice rows are the same 300 games for both agents
(seeds 502000-502299, which chose nothing), so they are the fair comparison: 272 against 189. What changed is under
[December 24](#december-24-ghosts-that-turn-when-the-real-ones-do).

**The December 23 agent** (`checkpoints/pacman_ahead_best.pt`, the `maze_ahead` view) had its own final
test on other games: level 1 in 98 of 100, level 2 in 66 (mark 50), level 3 in 35, level 4 in 19 and
level 5 in 9. The agent before it, `maze3`, is compared on its own final test and on 600
practice games that both played:

| agent | seeds | games | level 1 cleared | level 2 cleared | level 3 cleared | level 2 with 2+ lives | level 1 without dying | mean score |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `maze3`, final test | 70000-70099 | 100 | 96 | 38 | | 63 | 17 | 6,803 |
| December 23 agent, final test | 50000-50099 | 100 | 98 | 66 | 35 | 73 | 25 | 9,370 |
| `maze3`, practice games | 99000-99599 | 600 | 553 | 190 | 26 | 344 | 88 | 6,403 |
| December 23 agent, practice games | 99000-99599 | 600 | 588 | 386 | 173 | 454 | 181 | 8,953 |

The two final tests are different games; the practice rows are the same ones. What the gain
came from is under [December 23](#december-23-showing-where-the-ghosts-will-go).

The results below are from December 21, 2026 and earlier.

PPO rows: greedy policy, 100 games, with sticky actions (0.25) and start delays
(0-30) on; ± is the standard error (`eval_policy.py --sticky-action-prob 0.25
--start-delay-max-frames 30 --seeds 30000-30099`). No gate uses these seeds. The
first agent was measured on 20000-20099. The random row is 20 games with both off.
Dots count level 1 only, at most 244 a game.

| policy | score | level 1 dots | games clearing level 1 |
|---|---:|---:|---:|
| random | 555.5 | 53.4 | 0 of 20 |
| first agent (~5M steps, before the fix below) | 2,332 ± 42 | 172.3 | 0 of 100 |
| retrained from scratch (9M steps) | 6,513 ± 104 | 224.9 | 0 of 100 |
| same rewards, 19M more steps | 7,132 ± 75 | 229.7 | 0 of 100 |
| paid more for dots, 18M more steps | 6,947 ± 85 | 230.8 | 1 of 100 |
| **champion**: paid for dots and survival, 0.5M more steps | 6,798 ± 116 | 231.7 | 9 of 100 |
| same rewards at learning rate 1.5e-5, 0.5M more steps | 6,937 ± 123 | 233.5 | 14 of 100 |
| the same run at 1.0M steps | 6,958 ± 105 | 233.2 | 11 of 100 |
| practice starts from the 14-clear checkpoint, 3.0M more steps | 7,013 ± 143 | 232.7 | 18 of 100 |
| copied experts, then 6.0M steps with the new view and practice starts | 2,747 ± 9 | 236.5 | 1 of 100 |
| that agent, also paid to approach dots, 3.0M more steps | 3,033 ± 36 | 240.2 | 37 of 100 |
| the same run at 4.0M steps | 3,136 ± 49 | 239.9 | 42 of 100 |
| same settings, 5.0M more steps | 3,813 ± 76 | 241.4 | 73 of 100 |
| the same run at 10.0M steps | 4,867 ± 83 | 243.1 | 91 of 100 |
| maze view, copied the planner, three correction rounds (`maze3`) | 6,280 ± 213 | 243.1 | 88 of 100 |
| that agent, 2.0M steps of PPO | 6,169 ± 182 | 243.6 | 93 of 100 |
| second PPO run, 10M steps with practice starts | 6,813 ± 213 | 242.4 | 97 of 100 |

The lives an agent keeps, which this table does not show, are what set `maze3` apart. Games out
of 100 on seeds 70000-70099, same settings:

| agent | level 2 with 2+ lives | level 1 cleared | without dying | level 2 cleared | score |
|---|---:|---:|---:|---:|---:|
| best screen agent (the 91-clear row above) | 0 | 82 | 0 | 0 | |
| maze view, copied the planner | 30 | 69 | 2 | 4 | 4,622 ± 140 |
| after three correction rounds (`maze3`) | 63 | 96 | 17 | 38 | 6,803 ± 211 |
| that agent, 2.0M steps of PPO | 47 | 90 | 6 | 23 | 6,084 ± 181 |
| second PPO run, 10M steps with practice starts | 64 | 95 | 15 | 32 | 6,495 ± 198 |

Metric of the gate: highest level reached. The champion reaches level 2 in 9% of
games, with almost the same average dots and score as the agent it continued from.
"Champion" is the gate's word for that checkpoint. The maze-view agents came later and
were never gated against it. The `ppo_maze` reports compare each PPO checkpoint with
`maze3` (the copy the run started from, saved in that separate worktree as
`checkpoints/pacman_clear_champion.pt`, which is why the reports show the champion's
file name). Three of them promote a checkpoint on the gate's 20 games, a gain the
100-game tests below did not show. The furthest any agent got in these 100-game
tests to December 21 is level 5. Training logs (`runs/<run>/train.jsonl`) and checkpoints are kept
locally and gitignored; gate comparisons are tracked in `reports/`. The best local
checkpoint is `checkpoints/pacman_turns_best.pt`, the December 24 agent. The December 23 agent is
`checkpoints/pacman_ahead_best.pt`. `maze3` is
`checkpoints/pacman_best_maze.pt`; the
second PPO run's best is `checkpoints/ppo_maze_practice/step_9996288.pt` (also copied
to `checkpoints/pacman_best_rl.pt`).

How the champion was trained, each stage continuing from the one before. Reward
changes are made in a copy of `games/pacman.toml`. All stages use `--gamma 0.995
--ent-coef 0.01 --num-steps 256 --num-minibatches 8`.

| stage | steps | learning rate | score_scale | dot_eaten | ghost_eaten | death_penalty | level_clear_bonus |
|---|---:|---:|---:|---:|---:|---:|---:|
| from scratch | 10M | 2.5e-4 | 0.01 | 0 | 0 | -2 | 5 |
| paid more for dots | 18M | 2.5e-4 | 0.01 | 0.2 | 0 | -2 | 50 |
| paid for dots and survival | 0.5M | 5e-5 | 0 | 0.3 | 0.3 | -5 | 50 |

With score-only rewards a ghost is worth 20 to 160 dots, and 7 to 53 once dots paid
extra. Over 60 recorded games each, agents trained both ways had used all four energizers by the end of their second life in
nearly every game, and died on the last one with 10 to 14 dots left on average.
The last stage changed both the rewards and the learning rate. Resuming at 2.5e-4
set the policy back for most of the next 15M steps; resuming at 5e-5 had no such
drop in the first 0.5M. That run was stopped at 3.5M steps, and the champion is its
best checkpoint. A second run from the champion, at 1.5e-5, passed the gate twice and
was stopped at 1.0M steps. With 100 games each, its 14 and 11 clears are not clearly
better than the champion's 9.

### What was tried (to December 21, 2026)

In order:

- **Observation.** The 84x84 view used to keep single pixels, which left out 180 of
  the 244 dots. It now averages them. A small network located the
  dots about as well from either view (98.5% and 98.8%), so a from-scratch run was
  compared with the earlier one at the same settings. Training episodes from 2M to 3M
  steps averaged 193.1 dots and 2,752 points with the new view, 181.0 and 2,952 with
  the old. At the 3.0M gate it ate 205.2 dots against 193.4 but scored 2,967 against
  3,719. That is one run each. It passed the bar set beforehand, 186 dots, so new
  runs use the new view.
- **Practice starts.** A run from the 14-clear checkpoint, with the old view and
  `--practice-prob 0.75`, cleared 18 of 100 games at 3.0M steps. That was the
  most at the time, but short of the 22 set beforehand as the bar. Its clear rate in full training
  games stayed between 16% and 21%, so it was stopped.
- **Recorded games.** 13 of 16 public input recordings replay on MAME 0.289 to their
  listed scores, about 1.4M steps in all. Four reach level 256. An agent
  trained only to copy 11 of them picks the player's move 64% of the time in the
  other two, and 39% on level 1. Over the 100 test games it averages 132.4 dots and
  1,663 ± 59 points, with no clears. A run
  that continues from it with the new view and practice starts averaged 208.2 dots in
  full training games from 2M to 3M steps. The bar set beforehand was 205; the
  from-scratch run with the new view had 193.1. The two also differ in rewards and
  learning rate, so this does not show how much the experts helped. At 3.0M steps it
  averages 229.8 dots and 2,704 ± 11 points over the 100 test games, with no clears.
  At 6.0M steps it averaged 236.5 dots with 1 clear, and was stopped.
- **Paid to approach dots.** In 40 other games that agent failed 39 times, each time
  with at least three dots left, nearly always the same three near the top. A run
  from it with `dot_distance_scale = 0.05` and learning rate 4e-5 cleared 37 of 100
  games at 3.0M steps; the bar set beforehand was 22. Steps and learning rate changed
  along with the reward, so the gain is not all shown to come from the reward.
  At 4.0M steps it cleared 42, which is not clearly better than 37. A 10M-step run
  from there with the same settings cleared 73 at 5.0M steps; the bar set beforehand
  was 56. At 10.0M steps it cleared 91.
- **Losing lives.** No agent had cleared level 2 by then. In 100 other games (seeds
  70000-70099) the best agent never finished level 1 without dying: all 82 that
  reached level 2 did so on the last life. Two runs tried to change that from the
  91-clear checkpoint, and both missed the bar set beforehand. Neither replaces it.
  - `ppo_lives` used `--life-loss-ends-return`. Bar at 5M steps: 25 of 100 games
    reach level 2 with two or more lives. Result: 0, with 87 clears on the usual
    100 games.
  - `ppo_early` also started practice earlier (130, 115 and 100 dots left) and
    raised the entropy bonus from 0.01 to 0.03. Bar at 2M steps: 5 of 100 games
    played with training randomness get past 78 dots on the first life. Result: 0,
    with 60 clears. Both runs were stopped there.
- **A memorised route.** In 16 of 20 traced games the `ppo_lives` agent lost its
  first life with 78 dots left, 13 on one tile and 3 on the tile next to it. With
  training randomness, 1 of 200 games
  by the 91-clear and `ppo_lives` agents got past 78 dots on the first life, so
  training almost never sees it work.
- **The deaths are avoidable.** A search that saves and reloads MAME states, trying
  random moves from at least 60 steps before the first death, got past it in all 16 games
  tried and cleared level 1 on the first life in 6. It can retry bad luck, so
  this shows that a way through exists; it is not a score to compare with the agents.
- **A planner clears level 2.** The look-ahead planner above played 87 games of up to
  3,000 steps (seeds 100000-100086, sticky 0.25, start delay 0-30). A 160-game recording
  was stopped early, and these are all the games that had finished: no seed is missing
  from the range. It cleared level 1 in all 87, 37 of them without dying, and cleared
  level 2 in 54. These games predate a fix to the input held while a state loads. It
  plays by trying moves in the emulator first, so this is not a result for the trained
  agents. With that fix and a fuller search of each open move, 46 later games of up to
  3,000 or 6,000 steps cleared level 1 45 times, 34 of them without dying, and level 2 40 times.
- **Copying the planner from the screen failed.** Three copies, one with a round of
  corrections and one with mirrored and shifted frames, never reached level 2 in 100
  games each. They matched 99.9% of its moves in games they trained on and 67-69% in new
  ones.
- **The maze view fixed that.** A two-layer network on corridor distances matched about
  92% of the planner's moves in new games. Copying alone reached level 2 with two or
  more lives in 30 of 100 games (bar set beforehand: 25). The examples it learned from
  had one dot too many on every board, and ghosts waiting in their house counted as
  hunters; both were fixed before the next step. The 30 was measured before those fixes.
  The copy retrained after them, which the rounds started from, got 34 on the same test
  (78 level 1 clears, 10 level 2 clears).
- **Correction rounds.** The agent plays 80% of each game, the planner labels every
  step, and the network is trained again on everything so far, 112 new games a round. On
  the practice seeds (90000-90099) games with two or more lives went 36, 45, 56, 62, 54
  and level 2 clears 8, 18, 38, 39, 39 from before round 1 to after round 4. Round 3
  was kept and gives the 63 above.
- **PPO from there did not help.** 5M steps at learning rate 5e-5 with
  `--obs-mode maze`. The bar set beforehand was 78. On the practice seeds none of its
  ten checkpoints got more games to level 2 with two or more lives than the starting
  agent: the best was 60 at 2.0M steps, against 62, and that checkpoint got 47 on the
  test. The next best there (59, at 4.5M steps) got 53 on the test. Its average score in
  training games rose from about 4,300 in the first million steps to about 5,800 in the
  last, but those games sample moves and the tests play greedily. This is one run at one setting.
- **Second PPO run (December 21).** From `maze3` with `--practice-prob 0.75`, 10M
  steps at learning rate 5e-5, same reward. Bar set beforehand: 75 of 100 on the
  practice seeds 90000-90099 and 70 of 100 on the test seeds 70000-70099. On the
  practice seeds its ten checkpoints reached level 2 with two or more lives 49 to 70
  times; the best was the final 10M checkpoint with 70 (98 level 1 clears, 16 clean,
  38 level 2 clears, score 7,017 ± 229). It got 64/100 on 70000-70099 (95 level 1
  clears, 15 clean, 32 level 2 clears, score 6,495 ± 198) and 70/100 on 30000-30099
  (97 clears, 11 clean, 33 level 2 clears, score 6,813 ± 213). So it missed both bars.
  It edges `maze3` on lives on both test sets (64 against 63, 70 against 61), but on
  the 70000 test it clears level 2 less often (32 against 38) and scores less. Its
  training-game score, with 75% practice starts, rose from about 4,500 in the first
  million steps to about 6,900 in the last. This is one run at one setting.

**Older results predate a PPO fix.** The trainer used to read the done flag one
step late, so the last reward of an episode, including the final death penalty,
never reached earlier steps. This affects the first agent and every LLM and
Donkey Kong number below. The first agent was also published at 3,980:
that was one game, repeated on every seed because all randomness was off.

### December 23: showing where the ghosts will go

- **What was missing.** On 50,018 planned steps `maze3` picked 995 moves that lead to a death
  the planner could avoid, and in 97% of them the maze view called the move safe.
- **The `maze_ahead` view.** It keeps the maze view and adds 18 values. Every path Pac-Man can run
  for the next 24 tiles is played against the ghosts' own known rules: their targets, the order
  they prefer turns in, their speeds, and the clock that turns them round. For each direction
  the view gives the share of paths alive after 12 and after 24 tiles, the longest, and the most
  dots a surviving one eats. The last two values say whether the ghosts scatter and how long until that
  changes.
- **What it knows that a player could not.** It is computed from the game's memory, not from the
  screen. Two clocks in it are exact, and no player can see them: the one for the turn-round
  (`mode_timer`) and the time the ghosts stay frightened (`energizer_timer`, which the maze
  view has too). How much either helps on its own was not tested.
- **What it does not model.** Ghosts in the house and frightened ghosts stand still in it,
  Pac-Man does not speed up while they are frightened, and every turn he tries works, although
  sticky actions sometimes repeat the last move. In its final test it also kept level 5's
  tables from level 6 on, so Blinky sped up later in it than in the game. The tables now follow
  the game's own at `$0796` for every level.
- **How well its ghosts match the real ones.** Not exactly. In 18 games played for the review
  (seeds 310000-310017, levels 1 to 7) the view's ghosts were moved along Pac-Man's real path
  and compared with the real ones every 4 frames. A ghost was on the tile the view put it on
  in 92% of 12,175 cases after 16 frames and in 57% of 7,674 after 256 frames, about the
  length of a run; it was on that tile or the next in 96% and 78%. About 3% were four to six
  tiles off after 16 frames: the real ghost took another turn at the first junction than the
  view expected. The game is known to choose a ghost's turn a tile before it gets there, and
  the view chooses on arrival. Ghosts in the house at the start were not counted, stretches
  cut short by a death, an energizer or a new level were left out, and the two ends of the
  tunnel counted as far apart (under 3% of cases). On the first step after a reset, a lost
  life or a new level no heading is known yet and the view takes every ghost to have come in
  going up: in the 22 such cases a ghost was where it expected in 3. The script is not in
  the repository.
- **The gain came from the view.** The same network was copied from the same 789 planner games
  with each view. On seeds 99000-99299 the old view (`maze4`) cleared level 2 in 96 of 300
  games and the new one in 192; `maze3` got 99. Level 3 was cleared in 19, 87 and 12.
- **It did not come from corrections.** Games were restarted 2, 4 or 8 seconds before a death or
  late in a level, with the agent playing 80% and the planner labelling every step. With 1,631
  of these stretches the agent cleared level 2 in 197 of the same 300 games, 5 more than without
  them (95% interval -17 to +27). That is the December 23 agent. After a second round,
  2,532 in all, two weightings got 189 and 200 of 300 on seeds 99300-99599, where the agent they
  corrected got 189 and `maze3` 91.
- **No reinforcement learning.** The agent only copies the planner. PPO from it is the next section.

### December 23: PPO from starts just before lost lives

The setup and the rules, written down before the training run.

- **Question.** Does PPO improve `pacman_ahead_best.pt`, which only copied the planner? The
  comparison plays both nets with the corrected level tables.
- **What looked wrong in the earlier runs.** PPO trains the net as it plays when its moves are
  drawn at random by their odds, and tests play the likeliest move. A copy that shares its odds
  among nearly equal moves plays far worse when drawn. In 40 games each this net cleared level 2
  in 27 playing the likeliest move, and in 0, 10, 19 and 26 with its last layer multiplied by 1,
  2, 4 and 8. The two one-level runs used 2, and the two before them 1.
- **Episodes.** 95% start 15 to 60 steps before a life that env lost itself, on whatever level,
  and end after 120 steps or when the life is lost again. The rest are whole games, which take
  more than half of the steps. In a short first run these starts lasted until the next lost life,
  about 500 steps, so training saw no more of the moments before a death than plain games show.
- **Reward.** 5 for all the dots of a level together, 5 for clearing it and -5 for a lost life,
  each when it happens. Nothing for score or ghosts. Nothing earned after a lost life counts for
  the moves before it.
- **Learner.** Last layer times 6, learning rate 5e-5, clip 0.1, entropy bonus 0.001, gamma
  0.997 (the wait for the next life or level counts as one step), 8 envs of 512 steps an update,
  and 20 updates of the critic alone. The critic starts from one fitted to this reward on 120
  recorded games.
- **Trial.** 1M steps, the critic's own updates included, with a checkpoint about every 200,000. The one
  that clears most levels (1, 2 and 3 added up) on seeds 146000-146099 is measured against the
  start net on seeds 147500-147799. Ties go to more level 2 clears, then to the later one.
- **Stop** if it does not clear level 2 in more of those 300 games than the start net.
- **Pass** if it clears level 2 in at least 12 more, about one standard error of the difference,
  and does not reach level 2 with two or more lives in fewer. In between, the gain counts as not
  shown and no full run is advised.

**Result: in between, so no full run.** The rule chose the last of five checkpoints (198 levels
cleared on the 100 choosing games, the start net 177). On the 300 others, the same games for both nets:

| agent | level 1 cleared | level 2 cleared | level 3 cleared | level 2 with 2+ lives | level 1 without dying | mean score |
|---|---:|---:|---:|---:|---:|---:|
| `pacman_ahead_best.pt` | 296 | 189 | 72 | 222 | 83 | 8,529 ± 185 |
| after 1M steps of PPO | 288 | 195 | 80 | 226 | 92 | 8,872 ± 195 |

The difference on level 2 is 6 games with a standard error of 12, on level 3 8 ± 10 and on level 1
-8 ± 4. This is one run at one setting.

What seems to be in the way:

- **The view calls most deaths safe until they happen.** In 254 lost lives of the start net, the
  way it wanted half a second before (8 steps) still lived for 24 tiles in the view in 82% of
  cases. Over all steps that is 99%. PPO cannot learn from the view what the view does not show.
- **Repeated moves cost lives, and the view does not know of them.** With sticky actions at 0.05
  instead of 0.25 the start net cleared level 2 in 84 of 100 other games and level 1 without dying in
  55. At 0.25 it was 189 and 83 of 300. With none at all, 100 seeds gave only four
  different scores, so that says little.
- **What a life will still bring is hard to foresee.** The critic fitted to recorded games
  explained 19% of the variance of the returns in games it had not seen. In training, 58% of 250 starts
  near a lost life outlived 60 steps while the actor was frozen, 69% up to step 700,000 and 64%
  after it. The starts change with the agent, so these shares are not the same test.

This left three things to do in the view: ghosts that choose their turn a tile earlier, real headings on
the first step, and runs that miss a turn. They are in the
[next section](#december-24-ghosts-that-turn-when-the-real-ones-do).

```sh
OMP_NUM_THREADS=4 uv run python scripts/train_ppo.py --game pacman --obs-mode maze_ahead \
    --near-deaths 0.95 --life-loss-ends-return --resume data/nets/ahead_lives_critic.pt \
    --resume-logit-scale 6 --critic-warmup 20 --num-envs 8 --num-steps 512 \
    --num-minibatches 8 --update-epochs 4 --total-timesteps 1000000 --learning-rate 5e-5 \
    --gamma 0.997 --ent-coef 0.001 --clip-coef 0.1 --checkpoint-every 200000 --no-gate \
    --run-name near_deaths_trial
```

`ahead_lives_critic.pt` is `pacman_ahead_best.pt` with the fitted critic. The script that fitted
it is not in the repository.

### December 24: ghosts that turn when the real ones do

The `maze_turns` view (150 values) starts with the maze view, in which the ghosts now take their heading
and reach from their eyes. The rules for each step below were
written down before its games were played.

**What was measured in the game**, one frame at a time or over 100 games of the December 23 agent:

- A ghost chooses at the middle of a tile how it will leave the *next* one, and its eyes turn to that
  way two or three frames later. So the turn at the next middle can be seen about five pixels ahead.
- Speeds are 1/80 of a pixel a frame for each percent in the game's table. `maze_ahead` has 1% more.
- Between the mouths of the tunnel lie 32 more pixels, off the screen. Ghosts are slow on five tiles
  at each side, not six, and not off the screen.
- After a lost life Blinky does not hurry until Clyde has left the house.
- Of 7,700 turns the agent wanted where Pac-Man could also run straight on, 12% were missed: 5.5% when
  first wanted with 7 or 8 pixels left in the tile, 21% with 5.

**The view's ghosts.** They start with the turn their eyes show and use these numbers. The two views'
ghosts were moved along Pac-Man's real path and with the real clock, outside energizer time, in 200 games (seeds 500300-500499, which chose nothing),
starting every 20 steps. Share of ghosts on the tile the view put them on:

| frames ahead | looks | `maze_ahead` | `maze_turns` |
|---:|---:|---:|---:|
| 16 | 55,852 | 92.1% | 98.9% |
| 64 | 50,931 | 81.7% | 96.8% |
| 256 | 35,324 | 56.7% | 88.7% |
| 256, from the first step of a life | 689 | 47.6% | 100% |

**Missed turns.** For each way the view keeps the four values of `maze_ahead` and adds two: the chance
to live for 24 tiles if he takes this way now, choosing the best way at every tile while 12% of the
later turns are missed, and the same if he only tries to, so that this turn may be missed or a turn
back come a step late. The other new values are the way each ghost's eyes show. A call took 3.9 ms on
average on a busy machine, where `maze_ahead` took 1.8.

**The view without a net.** In the same 200 games the December 23 agent lost 645 lives with 14 steps of
play from 15 to 2 steps before the death. How often did a score flag the way the net wanted there, with
the threshold set to flag 5% of ordinary stretches of 14 steps?

| score | 2% false alarms | 5% false alarms |
|---|---:|---:|
| best of six scores from `maze_ahead` | 34% | 48% |
| `maze_turns`: 1 - the chance if he tries this way | 45% | 84% |

The rule was at least 15 of 100 more at 5%, with the lower end of the 95% interval above 5; it was 37 more
(33 to 41). The old view starts at a disadvantage: the net was trained on it and avoids what
it flags. On the 100 games used to build the view, the deaths it did not flag had 2.5 actions stuck in the last 16
steps, the others 1.1: mostly bad luck.

**Two copies.** The same 789 planner games, network and settings as before, with `--seed` 1 and 2; no
corrections, no stretches from before deaths and no reinforcement learning. The rule: better means more level 2
clears by over two standard errors, and the view counts as better only if both copies are. 300
practice games on seeds 501000-501299, stopped after level 2:

| agent | level 1 cleared | level 1 without dying | level 2 cleared |
|---|---:|---:|---:|
| the December 23 agent | 293 | 81 | 189 |
| `maze_ahead`, copied from the 789 games alone | 295 | 106 | 202 |
| `maze_turns`, seed 1 | 300 | 172 | 269 |
| `maze_turns`, seed 2 | 300 | 186 | 283 |

One standard error of a difference is about 10 games. Seed 2 was chosen: it is
`checkpoints/pacman_turns_best.pt`, the agent in the [results](#results-pac-man). What each change to the view is worth on its own was not
tested.

**What the view knows that a player could not.** The two exact clocks, as in `maze_ahead`: `mode_timer`
now also tells it that a ghost has been told to turn back but has not yet, and `energizer_timer`. The eyes are read from the
hardware's sprite registers, which are one frame ahead of the picture the bridge returns: in one game
of 10,000 frames they matched the eyes in the next picture in 17,339 of 17,652 looks.

**What it still leaves out.** Ghosts in the house and frightened ghosts stand still in it, Pac-Man never
turns back later in a run, and he does not speed up while ghosts are frightened. The share of missed turns is
fixed at what sticky actions of 0.25 cost.

**A known fault, left in.** The chance for a turn back that comes a step late is worked out from runs that
begin with that way. A run among them that comes round to its first tile again can only leave it by the same way,
or ends there and counts as lost. Mended, the value was another in 43 of 85,532 steps of 16 games of the agent
(seeds 508000-508015), by 0.22 at most. The agent was trained on the values as they are, so the view stays as it is.

**The old games had no eyes in them.** Their files hold no tilemap, no `mode_timer` and no pictures. The
dots were followed from the moves, the clock from Blinky's first steps, and the eyes from where each ghost went
next (right in 99% of steps outside the house). In 6 new planner games recorded with the real view (seeds 500900-500905)
all 150 values worked out this way were within 0.05 of the real ones in 88% of the steps. The scripts for this
are not in the repository, so the copy cannot be made again from it alone;
`plan_games.py --maze-view maze_turns` records new games with the view.

### Reproducing the maze-view agent

The correction rounds and the PPO run used these commands (the `data/plans` tree is
gitignored; keep it local). Seeds are disjoint from the test sets 10000-10019,
30000-30099, 70000-70099 and from 90000-90099, which selects checkpoints.

```sh
export KILLSCREEN_ROM_PATH=/path/to/mame/roms

# Rounds 1-4: 112 new games each, 80% played by the previous agent, planner labels all.
# The retrained copy the rounds started from is checkpoints/teach/maze0c.pt.
PREV=checkpoints/teach/maze0c.pt
for r in 1 2 3 4; do
  A=$((230000 + r * 1000)); B=$((A + 111)); N=m$r
  uv run python scripts/plan_games.py --seeds $A-$B --out data/plans/$N \
      --max-steps 6000 --policy $PREV --policy-share 0.8 --workers 26
  for s in $(seq $A $B); do ln -sfn "$PWD/data/plans/$N/$s" data/plans/all/${N}_$s; done
  uv run python scripts/pretrain.py --examples data/plans/all \
      --holdout first_100003 s0_200000 s0_200001 \
      ${N}_$A ${N}_$((A + 1)) ${N}_$((A + 2)) ${N}_$((A + 3)) \
      --game data/pacman_near.toml --out checkpoints/teach/maze$r.pt \
      --updates 30000 --batch 1024 --learning-rate 1e-3 --weight-decay 0.01
  PREV=checkpoints/teach/maze$r.pt
done

# PPO from the kept round 3 checkpoint (maze3). data/pacman_near.toml has
# name = "pacman_clear", so the gate writes checkpoints/pacman_clear_champion.pt;
# copy maze3 there first to compare against it, after backing up the old champion.
uv run python scripts/train_ppo.py --game data/pacman_near.toml --obs-mode maze \
    --resume checkpoints/teach/maze3.pt --num-envs 24 --num-steps 256 \
    --total-timesteps 5000000 --learning-rate 5e-5 --gamma 0.995 \
    --num-minibatches 8 --checkpoint-every 500000 --run-name ppo_maze

# Second PPO run: same command with --practice-prob 0.75 --total-timesteps 10000000
# --checkpoint-every 1000000 --run-name ppo_maze_practice.

# 100-game evaluation on the practice seeds (selection) and test seeds.
uv run python scripts/eval_policy.py --policy checkpoints/teach/maze3.pt \
    --seeds 90000-90099 --sticky-action-prob 0.25 --start-delay-max-frames 30 \
    --max-steps 30000 --workers 26 --out runs/maze3_90000.json
uv run python scripts/eval_policy.py --policy checkpoints/teach/maze3.pt \
    --seeds 70000-70099 --sticky-action-prob 0.25 --start-delay-max-frames 30 \
    --max-steps 30000 --workers 26 --out runs/maze3_70000.json
```

The recorded rounds started from `maze0c.pt` after the maze-view fixes.
`checkpoints/pacman_best_maze.pt` is a copy of `maze3.pt`.

The December 23 agent cannot be made again from this repository alone: the scripts that
restarted games before deaths and worked out the new values for the 789 old games are not in
it. `plan_games.py --maze-view maze_ahead` records new games with the view, and `pretrain.py`
trains on them with the settings above. No agent has been trained on games recorded that way.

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

## Text observation and LLM distillation (Flywheel)

`KillscreenEnv(obs_mode="text")` returns a ~1.2 KB prompt rendered from RAM and
video RAM: a 28x31 maze grid (walls, dots, energizers, Pac-Man, ghosts with
frightened/eyes glyphs) plus a status line with tile positions, ghost states,
dots remaining, level, lives and score. The layout and glyphs live in the
`[text]` section of `games/pacman.toml`; `killscreen/text.py` renders it.

- `scripts/export_teacher.py` plays the PPO champion and writes
  `(text state -> action)` JSONL rows in Flywheel's `messages` format, plus a
  held-out eval file.
- `flywheel/pacman.yaml` is a Flywheel config (started from `flywheel init`)
  for Qwen/Qwen3-0.6B LoRA with `eval.metric: command` and
  `scripts/flywheel_scorer.py`, which scores action agreement with the teacher.
- `scripts/gameplay_eval.py` loads the base model plus adapter and plays real
  Pac-Man through `KillscreenEnv` in lockstep, reporting score and highest
  level against random and the PPO teacher.

See `docs/flywheel-integration.md` for the design and
`docs/flywheel-proposal.md` for changes that would help Flywheel support
sequential gameplay evals.

### Distillation results (Pac-Man, seeds 10000-10002, greedy, max 2000 steps)

| policy | score | dots eaten | ghosts eaten | highest level |
|---|---:|---:|---:|---:|
| random | 586.7 | 57.3 | 0.0 | 1.0 |
| LLM: Qwen3-0.6B + LoRA adapter | 1,640 | 132 | 1.0 | 1.0 |
| PPO teacher (first agent, one game) | 3,980 | 182 | 5.0 | 1.0 |

- Flywheel run `pacman-8b27ad5656`: 10,907 training rows, LoRA r16, 682 steps,
  47 min on the Framework (ROCm), final train loss 0.22, valid loss 0.20,
  peak 1.5 GiB.
- Flywheel compare on 250 held-out states (`eval.metric: command` with
  `scripts/flywheel_scorer.py`, action agreement with the teacher):
  candidate **0.668** vs base **0.260**, delta +0.408, 95% interval
  [+0.328, +0.484], 122 better / 108 tied / 20 worse, clears the 0.01 margin.
  Report: `reports/flywheel_pacman_compare.md`. The candidate is not promoted;
  Flywheel requires human approval (`flywheel promote pacman-8b27ad5656
  -c flywheel/pacman.yaml --approve`).
- Gameplay: the adapter played real Pac-Man in lockstep with 0 invalid replies
  out of 3,045 steps, scored 2.8x random, and reached 41% of the teacher's
  score. It did not clear level 1. The base model replied `right` to every
  state; the adapter produced a varied action distribution. Greedy play is
  deterministic, so the three seeds are the same episode.

## Donkey Kong (second game)

The best player clears level 3 in **61 of 200 full games** it had never played (Dec 24, 2026),
starting from level 1, and level 4 in 5. It is six nets saved as one checkpoint: one for level 1's
barrels, one for the barrels of later levels, one for the conveyors, one for the elevators, one for
level 1's rivets and one for the rivets of later levels. The level and the screen decide which of them
plays. All six play from views made from the game's memory, not from the screen.

| final test, seeds 183000-183199, run once | reached | cleared | lives lost there |
|---|---:|---:|---:|
| level 1 barrels | 200 | 190 | 91 |
| level 1 rivets | 190 | 178 | 80 |
| level 2 barrels | 178 | 172 | 68 |
| level 2 elevators | 172 | 170 | 32 |
| level 2 rivets | 170 | 154 | 81 |
| level 3 barrels | 154 | 123 | 118 |
| level 3 conveyors | 123 | 102 | 82 |
| level 3 elevators | 102 | 90 | 41 |
| **level 3 rivets** | 90 | **61** | 65 |
| level 4 barrels, first time | 61 | 47 | 67, both times together |
| level 4 conveyors | 47 | 31 | 34 |
| level 4 barrels, second time | 31 | 14 | in the 67 above |
| level 4 elevators | 14 | 14 | 0 |
| **level 4 rivets** | 14 | **5** | 13 |
| level 5 barrels, first time | 5 | 2 | 5, both times together |
| level 5 conveyors | 2 | 1 | 1 |
| level 5 barrels, second time | 1 | 0 | in the 5 above |

It scored 37,987 on average and 96,400 at best.

- **Expect level 3 in about 1 of 4 games, not 61 of 200.** The practice games before the test, 200 on
  seeds 410000-410199, gave 42. The two counts differ by more than usual (19 games, about 2.2 standard
  errors). Together they are 103 of 400. The mark for the test was 30. A rule written before the
  practice games set it: their count less two standard errors, rounded down to a multiple of 5.
- **Level 4 was cleared in 5 of 200 games in the test and 5 of 200 in practice.** The best practice game
  got to level 5's rivets with 117,700 points. The players before this one cleared level 4 in 1 of 500
  practice games.
- **Level 4 shows the barrels twice,** before its conveyors and again before its elevators. The second
  time stops most games that get there: 17 of 31. `eval_policy.py` counts a screen once a level, so
  the second visits here are counted from the list of screens each game played. The lives lost
  are saved by level and screen only, so the two visits share one number.
- **Level 1 is cleared in about 92 of 100 games.** The same two nets play it as in the four-net
  player below: 826 of 900 over two final tests of 200, one of 100 and two practice runs of 200. The
  178 here and the 154 on level 2 are within chance of that player's 187 and 145.
- **On level 3 it is not shown to be better than the players before it.** Five nets, with the older elevator
  net and one rivet net, cleared it in 15 of 100 practice games
  ([The conveyor screen](#the-conveyor-screen)) and in 49 of 200 later ones, and in 53 of 200 with the
  second rivet net added ([The net for later rivets](#the-net-for-later-rivets-dec-24-2026)). That is 117
  of 500, against 103 of 400 here, which is within chance.
- **What did change is level 4's elevators.** In those 500 games they were cleared by 1 of the 24 that got
  there. With the new elevator net it is 9 of 9 in practice and 14 of 14 in the test.
- **On the elevators and conveyors, hand-written rules and forecasts do much of the work.** The nets are
  given what those work out (see [The elevator screen](#the-elevator-screen) and
  [The conveyor screen](#the-conveyor-screen)).

What each view knows before a player can:

- **Barrels, both nets:** whether the barrel Kong is about to throw is a wild one, 48 frames (12
  steps) before he lets it go. A barrel's turn onto a ladder is marked one frame before it moves down.
  The later net also gets the game's difficulty counter, which is not drawn but follows from
  the level and the time spent on the screen.
- **Rivets, both nets:** two counters, how long until each fireball next picks a direction and the
  clock that brings the next fireball. A new fireball can also be in memory one step before it is drawn.
  The net for later rivets also gets the difficulty counter, which sets the fireballs' speed, and how
  much longer a fireball that stands at the top of a ladder will stand there.
- **Elevators:** the same difficulty counter, and a new spring one frame before it shows. The game's
  memory holds a new spring up to 11 frames early and a fireball's next turn up to a step
  early, and the view leaves those out.
- **Conveyors:** the same difficulty counter, and three clocks that are not drawn: when
  the lower belt turns and when each of the two moving ladders sinks. They run regularly, so a player
  could count them. The memory holds a new pie up to 6 frames early and the fireballs' next turns,
  and the view leaves those out.

How the player does without them has been tested on level 1 alone: 96 of 100 first screens
with Kong's throw hidden, the same as with it, and 90 of 100 level 1 clears with the rivet counters
held still, against 91.

To play it, with the six checkpoints from the sections below:

```sh
uv run python scripts/join_nets.py --barrels checkpoints/dkong_barrels_best.pt \
    --later-barrels checkpoints/dkong_later_barrels_best.pt \
    --conveyors checkpoints/dkong_nets/dkong_conveyors.pt \
    --elevators checkpoints/dkong_nets/dkong_elevators_crossing.pt \
    --rivets checkpoints/dkong_rivets/rivets3_best.pt \
    --later-rivets checkpoints/dkong_rivets/dkong_later_rivets.pt --out checkpoints/dkong_level3_best.pt
uv run python scripts/eval_policy.py --game dkong --policy checkpoints/dkong_level3_best.pt \
    --seeds 410000-410005 --sticky-action-prob 0.25 --start-delay-max-frames 30 \
    --max-steps 30000 --workers 6
```

The 200-game tests were played by a scratch script that starts a new MAME process for every game,
with the same settings. On these six seeds `eval_policy.py` gave the same average score and number
of steps.

### The four-net player (Dec 23, 2026)

Before it, four nets cleared level 2 in **145 of 200 full games** in their own final test (seeds
155000-155199, run once, mark 130), after 153 of 200 in practice (seeds 159000-159199). They had no
net for the conveyors, an older elevator net, and one rivet net for all levels.

| | reached | cleared | lives lost there |
|---|---:|---:|---:|
| level 1 barrels | 200 | 197 | 91 |
| level 1 rivets | 197 | 187 | 82 |
| level 2 barrels | 187 | 180 | 85 |
| level 2 elevators | 180 | 170 | 54 |
| **level 2 rivets** | 170 | **145** | 99 |
| level 3 barrels | 145 | 115 | 113 |
| level 3 conveyors, with no net for them | 115 | 0 | 263 |

It scored 27,048 on average. The same command without `--conveyors` and `--later-rivets`, and with
`checkpoints/dkong_nets/dkong_elevators.pt`, joins it.

### The net for later barrels (Dec 23, 2026)

It plays the barrel screens from level 2 up, where barrels take ladders more often. From level 3
on the level 1 net lost every life to the opening wild barrel. **These are direct starts, not full
games:** each game was sent to the first barrel screen of a level with three lives
(`killscreen.dkong_start.start_at`).

| final test, seeds 142000-142199, run once | cleared | mark set beforehand | no life lost |
|---|---:|---:|---:|
| level 2 | **189/200** | 170 | 118 |
| level 3 | **179/200** | 140 | 101 |
| level 4 | **174/200** | 100 | 90 |
| level 5 | **174/200** | 100 | 103 |

The second and third barrel screens of levels 4 and 5, and levels above 5, were not measured. Most
lives go to rolling barrels and to barrels on or just off a ladder.

`--obs-mode dkong_levels` resumes from either narrower view with the same play and adds 46 values: the
level, the bonus and difficulty, where wild barrels will land, and which ladders barrels may come down.
The net on the way there, on practice seeds from 149000 (standard error about 5 games in 100 and 3
in 40):

| net | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|
| trained on level 1 only | 50/100 | 0/100 | 0/40 | 0/40 |
| first trial, levels 1 to 5 | 36/100 | 38/100 | 8/40 | 14/40 |
| short run, levels 2 to 5 | 74/100 | 55/100 | 10/40 | 15/40 |

And on seeds from 157000, which picked the last checkpoint among three that played almost alike:

| net | level 2 | level 3 | level 4 | level 5 |
|---|---:|---:|---:|---:|
| short run | 129/200 | 50/100 | 30/100 | 31/100 |
| full run, 6M steps on from it | 191/200 | 93/100 | 80/100 | 84/100 |

Joined with the level 1 and rivet nets only, with no net for the elevators, 35 of 40 full games
reached level 2 (seeds 158000-158039). 33 cleared its barrels, and all 33 ended on the elevators.

The first trial had got worse at level 1 (165 of 200 games against 192), so the joined
player keeps the level 1 net there. The short run copied 136 planner games (32 of them by a
planner that saw the game's luck) lightly onto the first trial and trained 475k steps from there. The
copy and the two runs, as they were started (one game in eight was held out):

```sh
uv run python scripts/pretrain.py --game dkong --barrel-view dkong_levels \
    --examples data/dklevel2/teach_old data/dklevel2/teach_new --holdout GAMES \
    --resume checkpoints/dklevel2_trial/step_0761856.pt --out data/dklevel2/copy_g.pt \
    --updates 600 --batch 1024 --learning-rate 3e-5 --weight-decay 0.001

OMP_NUM_THREADS=4 uv run python scripts/train_ppo.py --game dkong --obs-mode dkong_levels \
    --barrel-screen --starts data/dklevel2/starts_later --start-prob 0.4 \
    --levels 2,2,2,3,2,2,4,5 --resume data/dklevel2/copy_g.pt --resume-logit-scale 2 \
    --critic-warmup 5 --num-envs 8 --num-steps 1024 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 480000 --learning-rate 5e-5 --gamma 0.995 --ent-coef 0.001 \
    --clip-coef 0.1 --life-loss-ends-return --checkpoint-every 120000 --no-gate \
    --run-name dklevel2_third

OMP_NUM_THREADS=4 uv run python scripts/train_ppo.py --game dkong --obs-mode dkong_levels \
    --barrel-screen --starts data/dklevel2/starts_full2 --start-prob 0.4 \
    --levels 2,2,2,3,2,3,4,5 --resume checkpoints/dklevel2_third/step_0475136.pt \
    --critic-warmup 5 --num-envs 8 --num-steps 1024 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 6000000 --learning-rate 5e-5 --gamma 0.995 --ent-coef 0.001 \
    --clip-coef 0.1 --life-loss-ends-return --checkpoint-every 500000 --no-gate \
    --run-name dklevel2_full
```

`--levels` lists the levels the envs begin their games on, in turn. **Scratch scripts made the
rest:** the planner games, both folders of 400 saved starts, the copy that the first trial went on
from, and the direct starts in the tables. The repo's own way to record such planner games, which no
kept net has used:

```sh
uv run python scripts/plan_games.py --game dkong --barrel-level 2 --hide-luck \
    --seeds 144000-144047 --out data/dkong_plans/level2
```

`--barrel-level` records one barrel screen of that level per game. `--hide-luck` keeps the
planner from seeing the random number that the game will use, so its moves suit a net that
cannot see it either.

### The elevator screen

From level 2 on the elevators come before the rivets. Mario rides one lift up and jumps to
another going down, while springs cross the top ledge and two fireballs patrol. A net with a view
of its own (`obs_mode="elevators"`) copied a look-ahead planner that cannot see the game's next
random number, in 176 games and two rounds of corrections. PPO was not needed. These are direct starts
with three lives, on seeds 153000-153199, played once by a scratch script:

| level 2 elevators | cleared | without losing a life | lives lost |
|---|---:|---:|---:|
| the net | **200/200** | 168 | 38 of 238 |
| hand-written rules, no net | 198/200 | 159 | 52 of 250 |

**Most of this is the hand-written way up, not learning.** The move of those rules is one of the
view's inputs, and three lives are plenty for either. The net's smaller share of lives lost (16%
against 21%, standard error about 2.5 points each) is within chance. The net lost 15 lives to
fireballs, 14 to springs and 9 to falls.

Earlier on Dec 23 it was joined with the short run of the later-barrel net and the first rivet net.
That player cleared level 2 in 24 of 100 full games (seeds 154000-154099, played once):

| screen | reached | cleared |
|---|---:|---:|
| level 1 barrels | 100 | 95 |
| level 1 rivets | 95 | 72 |
| level 2 barrels | 72 | 46 |
| level 2 elevators | 46 | **44** |
| level 2 rivets | 44 | 24 |
| level 3 barrels | 24 | 9 |
| level 3 conveyors, which none of these nets knows | 9 | 0 |

On later levels springs come more often. The same net cleared 35 of 40 elevator screens on level 3
and 1 of 40 on level 4, where it does not get past the springs on the top ledge.

```sh
# The first games, 120 on level 2 and 56 on level 3.
uv run python scripts/plan_games.py --game dkong --elevator-level 2 --hide-luck \
    --seeds 170000-170119 --out data/elev/games/first --max-steps 6000 --workers 8
uv run python scripts/plan_games.py --game dkong --elevator-level 3 --hide-luck \
    --seeds 170200-170255 --out data/elev/games/first --max-steps 6000 --workers 8

# Round 1. Round 2: --policy copy1.pt, seeds 172000-172083 and 172200-172227, into round2.
uv run python scripts/plan_games.py --game dkong --elevator-level 2 --hide-luck \
    --policy data/elev/nets/copy0.pt --policy-share 0.8 \
    --seeds 171000-171083 --out data/elev/games/round1 --max-steps 6000 --workers 8
uv run python scripts/plan_games.py --game dkong --elevator-level 3 --hide-luck \
    --policy data/elev/nets/copy0.pt --policy-share 0.8 \
    --seeds 171200-171227 --out data/elev/games/round1 --max-steps 6000 --workers 8

# After each step a new copy of all the games so far. GAMES: a few held-out games per folder.
uv run python scripts/pretrain.py --game dkong --elevator-screen \
    --examples data/elev/games/first data/elev/games/round1 data/elev/games/round2 \
    --holdout GAMES --out data/elev/nets/copy2.pt \
    --updates 20000 --batch 1024 --learning-rate 1e-3 --weight-decay 0.01
```

On the seeds that picked it, the first copy and the ones after each of three rounds all cleared 100
of 100 and lost 23, 20, 16 and 19 lives. The 16 was kept by a rule written beforehand, but these are
too close to say that any round helped. The kept net is `copy2.pt`, after round 2.

### Level 4's elevators

From level 4 on a spring comes every second, and hand-written rules almost never get over the top ledge.
The way over it can be worked out ahead, though: when springs come is fixed, and each flies the
same path from one of 16 places. `killscreen.dkong_elevator_crossing` works out the chance that each move
gets Mario to the top, from what is on the screen alone. The look-ahead planner follows it there,
and the elevators view shows it to the net as 15 new values at its end.

**Final test, run once on Dec 24, 2026:** started directly on level 4's elevators with one life, the new
net cleared 182 of 200 (seeds 196000-196199). The mark set beforehand was 160.

Before it came these practice runs, also direct starts played by a scratch script:

| level 4 elevators | seeds | cleared | lives lost |
|---|---|---:|---:|
| planner before, one life | 191000-191049 | 2/50 | 48 |
| planner now, one life | 191000-191099 | **83/100** | 17 |
| planner now, three lives | 191100-191149 | 50/50 | 6 |
| the new net, one life | 195000-195199 | **176/200** | 24 |
| the net above, one life | 195000-195199 | 2/200 | 198 |
| hand-written rules, one life | 195000-195199 | 1/200 | 199 |
| the new net, three lives | 195200-195299 | **100/100** | 15 |
| the net above, three lives | 195200-195299 | 5/100 | 292 |

| three lives | seeds | new net | the net above | rules |
|---|---|---:|---:|---:|
| level 2 cleared (lives lost) | 195300-195399 | 100 (12) | 99 (18) | 100 (19) |
| level 3 cleared (lives lost) | 195400-195499 | 93 (50) | 93 (79) | 66 (151) |

Level 2 is within chance. On level 3 the new net loses 0.29 fewer lives a game than the net above
(standard error 0.11) and clears as many.

**The way over the ledge is worked out, not learned.** The net reads what each move is worth and had to
learn to use it. Copies of the same games without those values cleared 34 of 100 where this one's first
copy cleared 85 (seeds 194000-194099, which chose the net). In the final test it lost 8 lives to falls,
7 to fireballs and 3 to the clock, none of them on the top ledge. It now
plays in the best player, where level 4's elevators were cleared in all 14 full test games that got there,
with no life lost.

```sh
# The first games. Then one round with --policy and --policy-share 0.8, levels 2 to 5.
uv run python scripts/plan_games.py --game dkong --elevator-level 4 --hide-luck \
    --seeds 192000-192199 --out data/elev/games/first4 --max-steps 6000 --workers 10
uv run python scripts/plan_games.py --game dkong --elevator-level 5 --hide-luck \
    --seeds 192200-192259 --out data/elev/games/first5 --max-steps 6000 --workers 10

# From the net above, with its own games as 40% of each batch.
uv run python scripts/pretrain.py --game dkong --elevator-screen \
    --examples data/elev/games/first4 data/elev/games/first5 data/elev/games/level4_round1 \
    data/elev/games/first data/elev/games/round1 data/elev/games/round2 \
    --shares 200 60 180 129 82 82 --holdout GAMES --resume checkpoints/dkong_nets/dkong_elevators.pt \
    --out data/elev/nets/level4.pt --updates 20000 --batch 1024 --learning-rate 1e-3 \
    --weight-decay 0.01
```

### The conveyor screen

From level 3 on the second screen is one of conveyor belts. Pies ride two of its three floors of
belts, fireballs come out of the oil in the middle, and the two ladders to the top sink and rise.
A net with a view of its own (`obs_mode="conveyors"`) copied a look-ahead planner that cannot see
the game's next random number. PPO was not needed. These are direct starts on level 3 with three
lives, played once by a scratch script:

| level 3 conveyors | seeds | cleared | lives lost |
|---|---|---:|---:|
| the net | 163000-163199 | **182/200** | 145 of 327 |
| hand-written rules, no net and no search | 163000-163199 | 170/200 | 202 of 372 |
| the planner it learned from | 163000-163039 | 40/40 | 4 of 44 |

**Most of this is hand-written, not learning.** The rules play 17 simple plans ahead against the pies
and the measured odds of the fireballs. What comes out of that and the move they pick are inputs of
the net. The net's lead in clears is within chance: in 28 games only the net cleared, in 16 only the
rules (p = 0.10). It does lose 0.29 fewer lives a game (standard error 0.10). The planner, which tries
moves in the emulator, is far better than both. The net lost 103 lives to fireballs, 29 to pies and 13
to falls.

**Practice, not a final test:** the nets of the four-net player and this one, in 100 full games
(seeds 164000-164099, played once). No mark was set. The six nets that came after them had
the final test (see [Donkey Kong](#donkey-kong-second-game)).
Mario often reaches the conveyors with fewer than three lives, so he clears them less often than in
the direct starts:

| practice games | reached | cleared | lives lost there |
|---|---:|---:|---:|
| level 1 barrels | 100 | 96 | 47 |
| level 1 rivets | 96 | 89 | 40 |
| level 2 barrels | 89 | 80 | 50 |
| level 2 elevators | 80 | 80 | 12 |
| level 2 rivets | 80 | 74 | 52 |
| level 3 barrels | 74 | 62 | 48 |
| level 3 conveyors | 62 | 45 | 48 |
| level 3 elevators | 45 | 32 | 27 |
| **level 3 rivets** | 32 | **15** | 39 |
| level 4 barrels | 15 | 9 | 15 |
| level 4 conveyors | 9 | 5 | 6 |
| level 4 elevators | 3 | 0 | 4 |

Level 4 shows the barrels again after its conveyors. Of the 5 games that got there 3 cleared them,
and lives lost there are in the row of level 4's barrels. The saved results listed each screen once,
so the 5 are counted from where the lives were lost; two of those games were played again to check. The standard error of the 15 is about 4
games.

The first games and the first copy of them:

```sh
uv run python scripts/plan_games.py --game dkong --conveyor-level 3 --hide-luck \
    --seeds 184000-184119 --out data/dkong_plans/conveyors --workers 8
uv run python scripts/pretrain.py --game dkong --conveyor-screen \
    --examples data/dkong_plans/conveyors --holdout 184006 184016 184026 184036 184046 184056 \
    184066 184076 184086 184096 184106 184116 \
    --out checkpoints/teach/dkong_conveyors.pt --updates 4000 --batch 1024 \
    --learning-rate 1e-3 --weight-decay 0.01
```

A first planner did not follow the rules where its search found nothing better. Copies of its games
cleared 55 to 75 of 100 on the seeds that pick the net (162000-162099), where the rules cleared 86, so
it was dropped. The kept planner plays by the rules unless its search finds something clearly better.
Its first copy cleared 90 there, and the copies after two rounds of 80 correction games 91 and 93: too
close to say that the rounds helped. The last one is the kept net, `dkong_conveyors.pt`.

`pretrain.py` saves the actor and the critic that did best on the held-out games, for every Donkey
Kong screen. No kept net was saved at its last update: the logs of this net and of the elevator net
show the best being kept, and so do those of two `dkong_levels` copies made ten minutes before the
one behind the later barrel net, whose own log was not kept. A merge had since narrowed this to the
first barrel view and the rivets, so for a few hours the elevator and `--barrel-view` commands
above saved the last update.

### The net for later rivets (Dec 24, 2026)

Fireballs get faster with the game's difficulty: they move on 4 of 8 frames when the rivets of level
1 begin, on 5 on level 2 and on 6 on level 3, and the difficulty goes up while a screen is played. The
rivet net learned on level 1 only. A second net now plays the rivets from
level 2 up, and level 1 is played move for move as before.

**Practice, not a final test.** One life, started straight at the rivets, the same starts for both
nets, on seeds 404000-404399, which chose nothing:

| rivets cleared with one life | net trained on level 1 | new net | difference (standard error) |
|---|---:|---:|---:|
| level 2 | 251/400 | 270/400 | +4.8 points (3.3) |
| level 3 | 149/400 | 176/400 | +6.8 points (3.3) |
| both | 400/800 | **446/800** | +5.8 points (2.3) |

**The gain is small.** Over both levels it is beyond chance (p = 0.015), on level 2 alone it is not. The new net
still loses more than half its lives on level 3: 198 to fireballs and 26 in gaps or off a floor end.

In 200 full games (seeds 406100-406299, practice) with the other nets unchanged:

| | without it | with it |
|---|---:|---:|
| level 2 rivets, cleared of reached | 162/174 | 164/174 |
| lives lost there | 92 | 64 |
| level 3 rivets, cleared of reached | 49/80 | 53/89 |
| lives lost there | 79 | 78 |

It loses fewer lives on level 2 (0.14 a game, standard error 0.065). Four more games clear level 3, which is
within chance: 39 games went only its way and 35 only the other.

**Why not copy the planner.** Kept from seeing the game's random number, the look-ahead planner cleared
62 and 30 of 100 on levels 2 and 3 with one life, and the old net 68 and 37 from the same starts
(seeds 400100-400199). So the new net was trained with PPO from the old one, on levels 2 and 3 alone:

```sh
OMP_NUM_THREADS=4 uv run python scripts/train_ppo.py --game dkong --obs-mode rivets \
    --rivet-screen data/r4_arrivals --barrel-net checkpoints/dkong_barrels_best.pt \
    --starts data/r4_starts --start-prob 0.5 --partly-cleared 0.5 \
    --resume checkpoints/dkong_rivets/rivets3_best.pt --critic-warmup 10 \
    --num-envs 10 --num-steps 512 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 6000000 --learning-rate 3e-5 --gamma 0.997 --ent-coef 0.001 \
    --clip-coef 0.1 --checkpoint-every 500000 --no-gate --run-name later_rivets
```

A scratch script made the starts with `start_at`: 300 arrivals on level 2 and 150 on level 3, and 202
machines from 15 to 60 steps before the old net lost a life. Training draws them by level and rivets
left, more often where lives were lately lost. An earlier try with one net for levels 1 to 3 got
worse on level 1 and no better on the others, and was stopped after 1.3M steps.

A check set beforehand asked for 12 more clears of 400 at 1M steps, and the net had 20 more. From 1M
to 5M steps the checkpoints were level (208 to 219 of 400 on seeds 403000-403199). The last one, at 6.0M,
had 229 there and the most over 403000-403399 (468 of 800, the next 456), so it was chosen.

It is one of the six nets of the best player, joined with `--later-rivets`.

### The rivet net (Dec 23, 2026)

With the barrel net below it cleared level 1 in **95 of 100 games** of its own final test (Dec 23,
2026, seeds 40000-40099, run once; mark 60). 99 reached the rivets, 83 cleared the level with two or
more of the three starting lives and 61 without losing one. The pair lost 34 lives on the barrels and
27 on the rivets: 21 to fireballs, 4 in gaps and 2 off a floor end. The first pair had cleared 49 of
100, on other seeds (see [The rivet screen](#the-rivet-screen)).

It started from an earlier net (322 values, not the one in the first pair) that had copied a
look-ahead planner, and was trained further with PPO. Three things changed at once, so how much each one helped is not known:

- **It sees where fireballs can go.** The `rivets` view now adds what the game notes for each
  fireball, and the odds that each of ten plans (stand, walk, jump, climb) meets one.
- **It practises just before lost lives.** Files from 232 games of the earlier net, each saved 15
  to 60 steps before it lost a life on the rivets, and states the env saves the same way.
- **Waiting costs.** More than 80 steps without getting further costs 0.01 a step.

**It holds two counters a player cannot see:** how long until each fireball next picks a direction,
which is also used in the odds, and the clock that brings the next fireball. A new fireball can
also be in memory one step before it is drawn (5 of 35 in six games). Which direction a fireball
will pick is not in the view, nor is the game's random number, though that clock is one of the three
numbers the game adds up to make it. The rest is on the screen or can be worked out from how things
on it move, with two small exceptions seen over 12 lives. The game's note of a ladder was set 17
times for a ladder down that the fireball then did not take. And a new direction was in memory up to
9 frames before the fireball moved that way (within one frame in 460 of 501 changes), mostly when it turned
to the slow walk left. With both counters held at a fixed value, the pair cleared 90 of the practice
games 145000-145099 and lost 46 lives on the rivets, against 91 and 44 with them. Training without
them was not tried.

The same barrel net played every row here, on seeds 145000-145299, which picked the checkpoint:

| rivet net | of 300 games: level 1 cleared | two or more lives | no life lost | lives lost on the rivets |
|---|---:|---:|---:|---:|
| the earlier net it started from | 242 | 180 | 93 | 253 |
| after 3.0M steps | 269 | 214 | 130 | 145 |
| after 3.5M steps | 272 | 213 | 122 | 158 |
| **after 6.0M steps, the pick** | **277** | 227 | 137 | 117 |

The gain over the earlier net is well outside chance (41 games against 6 went only one way). The
lead over the other two checkpoints is not. On a first pass over seeds 144000-144199 the earlier
net cleared 154 of 200, and the twelve checkpoints 165, 175 and 177 up to 1.5M steps and 179 to
187 from 2M on.

### The barrel net (Dec 22, 2026, evening)

It clears the first screen in **99 of 100 games** it had never played: 95 with two or more lives
left and 67 without losing one. The mark set before training was 85.

| agent | seeds | games | first screen cleared | two or more lives | no life lost |
|---|---|---:|---:|---:|---:|
| first agent, practice | 95100-95299 | 200 | 157 | 128 | 83 |
| new agent, practice | 95100-95299 | 200 | 192 | 177 | 135 |
| new agent, choosing between checkpoints | 97000-97299 | 300 | 295 | 278 | 211 |
| **new agent, final test** | 96000-96099 | 100 | **99** | 95 | 67 |

The agents play greedily and alone, with sticky actions 0.25 and a start delay of 0-30
frames. Each of these games ran in a new MAME process and stopped once the screen was cleared.
Ten checkpoints played the practice games and three of them the next 300, where the ones at
5.06M, 4.05M and 2.53M steps cleared 295, 289 and 288. The final test was run once. It cost 39
lives.

The new agent started as the first one and was trained further with PPO. Three things changed at
once, so how much each one helped is not known:

- **It sees when barrels arrive.** `obs_mode="dkong_wide"` adds when barrels will pass over the
  ladders ahead and reach Mario, what each barrel is doing, and the throw Kong is making.
- **It knows a wild barrel before a player can.** The view reads Kong's throw from the game's
  memory. A wild barrel is marked there as the throw starts, 48 frames (12 steps) before Kong
  lets it go, and on the screen that throw looks like any other until then. Played with
  Kong's values set to zero, the agent cleared 96 of the practice games 95100-95199, as many
  as with them (98 with only the kind of barrel hidden). Training without them was not tried.
- **It practises just before lost lives.** 80% of the training episodes start from a saved game.
  About half of those are from 250 games of the first agent: two thirds from 20, 30 or 45 steps
  before it lost a life, the rest from random steps. The others are from 15 to 45 steps before
  the agent in training lost one itself. The other 20% are whole games, which after the first
  8 of an env start from one of those 8 saved beginnings with a new start delay.
- **A lost life or a clear is paid at once,** not when the game's counters change.

The run stopped at 5.3M of 6M planned steps, when the disk for temporary files ran out of file
slots. In training it had cleared about 93% of its whole games from 3.3M steps and 95-97% from
4.2M, so it was not resumed.

**It is for level 1.** On the barrel screens of later levels the first agent cleared 8 of 40
practice starts on level 2 and none on levels 3 to 5. The new one cleared 50 of 100 on level 2 and
none on levels 3 to 5, so another net plays those.

### The first agent (Dec 22, 2026, morning)

It cleared the first screen in 79 of 100 games in its own final test. The mark was 60.

| agent | games | first screen cleared | two or more lives | no life lost |
|---|---:|---:|---:|---:|
| look-ahead planner (the teacher) | 160 | 158 | - | 114 |
| copy of the planner | 300 | 181 | 132 | 66 |
| PPO from that copy (6M steps), practice seeds | 300 | 245 | 199 | 111 |
| **the same agent, final test** | 100 | **79** | 59 | 37 |

The practice seeds, 91000-91299, picked the checkpoint. The final test is seeds
70000-70099, run once with `eval_policy.py --workers 24 --max-steps 30000`. The copy was
measured with the prototype's player, which gave the PPO agent 236 on the practice seeds.

- **The view did the most for copying.** From 160 raw RAM values a copy of the planner cleared 0
  of 100 games. From the route view it cleared 29.
- **Correction rounds helped, then stalled.** Three rounds of 112 games, with the agent
  playing 80% and the planner labelling every step, took copies to 50-60%.
- **PPO got past that.** It is paid for progress along the route and charged for lost
  lives, so it learns which mistakes cost a life.
- **The planner sees the game's luck.** A save state holds the random number, so its tries
  show which barrels will come down a ladder. With that hidden it cleared 41 of 48 games
  instead of 48, but copies trained on those games were no better.
- **It lost most lives at the ladder at x=91** on the fourth girder.

### The rivet screen

On the rivet screen Mario takes eight rivets by walking over them while fireballs hunt him, and
must jump the gaps they leave. One net plays the barrels, another the rivets, saved as one
checkpoint.

**The first pair (Dec 22, 2026)** used the first barrel agent. On its final test, seeds
30000-30099, run once:

| | of 100 games |
|---|---:|
| reached the rivet screen | 76 |
| cleared level 1 | **49** |
| cleared the rivets without losing a life there | 27 |

**The mark set beforehand was 50, so this missed it by one.** The same net cleared level 1 in
61 of 100 and 115 of 200 games on the practice seeds, which helped pick it. On the final test
82 lives were lost on the rivets: 62 to fireballs, 13 in gaps, 5 to the bonus timer, one off a
floor end and one to Kong.

The first pair's rivet net copied a look-ahead planner for this screen and was then trained with PPO for 6M
steps. The training ran from prototype scripts. The code here plays their nets the same. Its
`rivets` view has since grown from 214 to 431 values: what the game itself notes for each
fireball, and the odds that each of ten plans (stand, walk, jump, climb) meets one. A shorter
net still plays, and `--resume` widens it with the same play. The
prototype first trained the critic alone, which is now `--critic-warmup`, and here each life is
an episode of its own.

**The new rivet net** was trained with the code here, in two runs:

```sh
OMP_NUM_THREADS=4 uv run python scripts/train_ppo.py --game dkong --obs-mode rivets \
    --rivet-screen data/dkong_arrivals --barrel-net data/nets/barrels.pt \
    --starts data/dkong_rivet_starts --start-prob 0.7 --partly-cleared 0.5 \
    --resume data/nets/r2_meta.pt --critic-warmup 10 \
    --num-envs 8 --num-steps 256 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 500000 --learning-rate 5e-5 --gamma 0.997 --ent-coef 0.001 \
    --clip-coef 0.1 --checkpoint-every 100000 --no-gate --run-name rivets3_trial

OMP_NUM_THREADS=4 uv run python scripts/train_ppo.py --game dkong --obs-mode rivets \
    --rivet-screen data/dkong_arrivals --barrel-net data/nets/barrels.pt \
    --starts data/dkong_rivet_starts --start-prob 0.7 --partly-cleared 0.5 \
    --resume checkpoints/rivets3_trial/step_0499712.pt \
    --num-envs 12 --num-steps 256 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 6000000 --learning-rate 5e-5 --gamma 0.997 --ent-coef 0.001 \
    --clip-coef 0.1 --checkpoint-every 500000 --no-gate --run-name rivets3_full
```

The steps in the table above count the second run alone. `r2_meta.pt` is the earlier net with the
settings `--resume` asks for filled in, and `barrels.pt` the first barrel agent. The arrivals were
222 states from `save_arrivals.py`. The 232 starts came from a scratch script that kept one
lost life per game, a random 15 to 60 steps before it (seeds 280000-280599).
`save_dkong_starts.py --rivets` gives nearly the same: one file for each of `--leads` before every
life lost on the rivets. No net has been trained on its files.

To join two nets and play level 1:

```sh
uv run python scripts/join_nets.py --barrels checkpoints/ppo_dkong_wide/step_5059200.pt \
    --rivets checkpoints/rivets3_full/step_5999616.pt --out checkpoints/dkong_level1.pt
uv run python scripts/eval_policy.py --game dkong --policy checkpoints/dkong_level1.pt \
    --seeds 145000-145005 --sticky-action-prob 0.25 --start-delay-max-frames 30 \
    --max-steps 30000 --stop-after-level 1 --workers 6
```

The games of Dec 23 were played by a scratch script that starts a new MAME process for every game.
On these six seeds `eval_policy.py` gave the same clears and lives lost.

A seed fixes only the first game of a MAME process, so give `--workers` as many as there are
seeds to repeat the games one by one. `eval_policy.py` prints the level 1 clears. Its "clean"
and "at least 2 of the starting lives" counts go by lives lost, because Donkey Kong hands out
an extra life on the way.

To train a rivet net from nothing, record games through both screens, copy them, save machine
states from where the rivets start, and run PPO from those:

```sh
uv run python scripts/plan_games.py --game dkong --seeds 120000-120159 --max-steps 6000 \
    --out data/dkong_plans/level1 --workers 26
uv run python scripts/pretrain.py --game dkong --rivet-screen \
    --examples data/dkong_plans/level1 --holdout $(seq 120000 16 120159) \
    --out checkpoints/teach/dkong_rivets.pt --batch 1024 --learning-rate 1e-3 --weight-decay 0.01
uv run python scripts/save_arrivals.py --policy checkpoints/dkong_champion.pt \
    --seeds 130000-130159 --out data/dkong_plans/arrivals
uv run python scripts/train_ppo.py --game dkong --obs-mode rivets \
    --rivet-screen data/dkong_plans/arrivals \
    --barrel-net checkpoints/ppo_dkong_route/step_5996544.pt \
    --resume checkpoints/teach/dkong_rivets.pt --resume-logit-scale 2 \
    --num-envs 12 --num-steps 256 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 6000000 --learning-rate 5e-5 --gamma 0.995 --ent-coef 0.001 \
    --clip-coef 0.1 --run-name ppo_dkong_rivets
```

`--starts DIR --start-prob P` starts that share of the episodes just before a life was lost
there, from machines that `save_dkong_starts.py --rivets` saved or that the env saved itself.
More than 80 steps without getting further costs 0.01 a step.

The gate plays each checkpoint joined to the barrel net and may promote that joined checkpoint
to `checkpoints/dkong_champion.pt`. A joined checkpoint cannot be joined again, so
`--barrel-net` refuses the champion file: give it the barrel net's own checkpoint.

The state files hold parts of the ROM. Keep them, like the recorded games, out of the repository.

### Adding the game

`games/dkong.toml` was added using only the add-a-game guide, with the
Donkey Kong reverse-engineering notes as the first source for the RAM map and every
address verified empirically on MAME 0.289. The second game forced three
format fixes, all in the format rather than in the game:

- `[[ram_records]]`: ten barrel slots and five fireball slots at a fixed
  stride expand into `barrel_<i>_<field>` RAM fields.
- `[reward].potential_field` / `potential_scale`: potential-based shaping on
  a state field. Donkey Kong's score is sparse (100 points per barrel jumped,
  nothing for climbing), so `mario_y` with scale -1 rewards height progress
  and cancels out over a jump.
- `[game].level_offset`: Pac-Man's level RAM is 0-based and Donkey Kong's is
  1-based; `level_offset` keeps the headline "highest level reached" metric
  correct for both.

### Earlier agents

Results (20 held-out seeds 10000-10019, max 3,000 steps; random baseline uses
random actions, the other rows use the seeded stochastic policy). The first two PPO rows used no sticky actions or start
delay; rows from `dkong_combo` onward use the default sticky 0.25 and start delay
30. True height excludes jumps; the old 14.3 and 15.6 px heights were jump height.

| policy | score | true height (px) | ladder games | screens cleared | notes |
|---|---:|---:|---:|---:|---|
| random | 65.0 | - | - | - | 20 games |
| PPO, score-only reward (800k steps) | 195 ± 43 | - | - | - | old settings |
| PPO, score + height shaping (800k steps) | 205 ± 29 | - | - | - | old settings |
| PPO with combined jump actions (1.2M steps) | 120 ± 24 | 4.6 | 5/20 | 0 | pixels+ram |
| PPO with dkong RAM view (1.2M steps) | 165 ± 37 | 3.2 | 6/20 | 0 | best checkpoint 190 ± 34 |
| teacher imitation (dkong RAM view) | 225 ± 33 | 112.2 | 20/20 | 0 | 94% holdout action accuracy |
| PPO fine-tuned from the teacher (1.2M steps) | 410 ± 45 | 114.5 | 20/20 | 0 | best of these |

± is the standard error over the 20 seeds; `scripts/eval_dk_sample.py`
reproduces the sampled PPO rows and reports ladder and height metrics. Shaping
alone made no measurable difference, and combined actions alone did not get the
agent up a girder. A compact RAM view (`obs_mode="dkong"`) with Mario, barrels,
fireballs and the ladder table, plus a small hand-written level-1 teacher
(`scripts/collect_dkong_teacher.py`), was the change that worked: imitation
climbs in every test game. PPO from that checkpoint raises the score from 225 to
410 but not the height (114.5 px against 112.2). The 410 row is the last
checkpoint of the run; the two earlier ones scored 360 and 405 on the same
seeds. Greedy play scores 0 for the first four PPO rows, 280 for the imitation
policy and 385 for the fine-tuned one, which the gate promoted to
`checkpoints/dkong_champion.pt`. None of these cleared a screen. The
teacher they copied never showed the way: it went up the broken ladder at x=107,
where Mario stops about 145 px above the start. The teacher script now takes the full ladder
at x=203 and cleared the first screen in 2 of 12 trial games; the examples and
checkpoints have not been remade with it. The old `pixels+ram` checkpoints no
longer match the current game definition because the ladder and jump RAM fields
changed `state_keys()`.

The rows above that use the dkong RAM view had an older one: 160 raw values, with every
barrel, fireball and ladder slot in memory order. `obs_mode="dkong"` is now a view of the
way up the barrel screen, with 111 values: Mario's girder, state and speed, the ladder to
take next and the distance left to the top, and the barrels and fireballs that matter to
him, nearest first. Checkpoints trained on the old view no longer play. Recorded games
still work, because `pretrain.py` works the view out from their saved RAM states. If
`checkpoints/dkong_champion.pt` is from the old view, move it away before training.

### Training it

Record games with the look-ahead planner, copy them, then run PPO on the barrel screen
alone. The first agent also copied the three correction rounds, and its copying and PPO
ran from a prototype script with the same view, reward and PPO settings. The full run has not been
repeated with these commands:

```sh
uv run python scripts/plan_games.py --game dkong --seeds 120000-120159 \
    --out data/dkong_plans/route --workers 26

# --examples takes several folders; --holdout names the games kept for testing.
uv run python scripts/pretrain.py --game dkong --examples data/dkong_plans/route \
    --holdout $(seq 120000 16 120159) --out checkpoints/teach/dkong_route.pt \
    --updates 5000 --batch 1024 --learning-rate 1e-3 --weight-decay 0.01

uv run python scripts/train_ppo.py --game dkong --obs-mode dkong --barrel-screen \
    --resume checkpoints/teach/dkong_route.pt --resume-logit-scale 2 \
    --num-envs 32 --num-steps 256 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 6000000 --learning-rate 5e-5 --gamma 0.995 --ent-coef 0.001 \
    --clip-coef 0.1 --life-loss-ends-return --checkpoint-every 1000000 \
    --run-name ppo_dkong_route

uv run python scripts/eval_policy.py --game dkong --workers 24 \
    --policy checkpoints/ppo_dkong_route/step_5996544.pt --seeds 90000-90099 \
    --sticky-action-prob 0.25 --start-delay-max-frames 30
```

The new agent was trained with these commands, from the first agent's checkpoint:

```sh
uv run python scripts/save_dkong_starts.py --seeds 250000-250249 --out data/dkong_starts \
    --policy checkpoints/ppo_dkong_route/step_5996544.pt

OMP_NUM_THREADS=4 uv run python scripts/train_ppo.py --game dkong --obs-mode dkong_wide \
    --barrel-screen --starts data/dkong_starts --start-prob 0.8 \
    --resume checkpoints/ppo_dkong_route/step_5996544.pt \
    --num-envs 12 --num-steps 680 --num-minibatches 8 --update-epochs 4 \
    --total-timesteps 6000000 --learning-rate 5e-5 --gamma 0.995 --ent-coef 0.001 \
    --clip-coef 0.1 --critic-warmup 5 --life-loss-ends-return --checkpoint-every 500000 \
    --no-gate --run-name ppo_dkong_wide

uv run python scripts/eval_policy.py --game dkong --workers 20 \
    --policy checkpoints/ppo_dkong_wide/step_5059200.pt --seeds 95100-95119 \
    --sticky-action-prob 0.25 --start-delay-max-frames 30 --max-steps 30000
```

As many workers as seeds gives each game its own MAME process, as in the tables. If `/tmp` is
small or crowded, set `TMPDIR` to a folder on disk before a long run.

`plan_games.py --policy` lets a checkpoint play part of each game while the planner
records what it should have done, as for Pac-Man. `--barrel-screen` pays for progress
along the route, takes 5 for a lost life, pays 10 for the clear and ends the episode
there; gates and evaluation still play full games. `--obs-mode dkong_wide` resumes from a
`dkong` checkpoint with the same play and adds 97 values, mostly when barrels will pass over
the ladders ahead. `--starts DIR` starts `--start-prob` of the episodes just before a life was
lost, from machines that `scripts/save_dkong_starts.py` saved (keep them in `data/`) or the env
saved itself. It also pays for a lost life or a clear at once, where `--barrel-screen` alone
pays when the counters change, and does not train on the wait between lives. `--critic-warmup`
gives the resumed critic some updates alone to learn that. `eval_policy.py` prints how many games
cleared the first screen, with two or more lives, and without losing one.

## Q*bert (environment, planner and agent)

`games/qbert.toml` plays Q*bert in `KillscreenEnv`. In a final test on 100 games it had never
played (Dec 23, 2026, seeds 62000-62099, run once), the agent cleared level 1, which is four
rounds, in 99 games, level 2 in 28 and level 3 in none. The mark set before training was 50 for
level 1. A random policy scores 101 ± 14 over 20 games and never clears a round.

The agent is a copy of a look-ahead planner with two correction rounds. No reinforcement learning
was used. It plays from a view made from the game's memory, not from the screen. The view works out
the chance to live through each hop over the next 1.8 seconds. It does not know which way a ball
or a side walker will turn, nor what arrives next. It does know clocks that the screen does not
show: how long each enemy stands before its next hop, when the next enemy comes, how long a freeze
lasts, and how many green balls are still to come in the round.

The planner (`killscreen.qbert_planner`) tries moves in the emulator. Over 20 games
with sticky actions and random start delays it cleared level 1 in all 20 and level 2 in 19,
and lost 1.4 lives a game, mostly to Coily. `obs_mode="qbert"` tells an agent what each hop
would do and where the enemies are, and `until_ready=True` asks it for one choice per hop
instead of one every 4 frames.

```bash
uv run python scripts/plan_games.py --game qbert --seeds 61000-61099 \
    --out data/qbert_plans --max-steps 8000
```

The recorded games the agent copied stop when level 3 starts; the script now goes on to the end
of level 3.

- **The final test and the practice games before it**, with sticky actions 0.25 and start delays of
  0-30 frames, played to game over or 8,000 choices:

  | games | level 1 | at most 1 life lost on it | no life lost on it | level 2 | level 3 | rounds a game | score |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | practice, seeds 63200-63399 | 195 of 200 | 164 | 89 | 53 | 0 | 6.63 | 37,573 |
  | **final test, seeds 62000-62099** | **99 of 100** | 83 | 46 | **28** | **0** | 6.77 | 39,487 |

- **What kills it.** In the final test it lost 560 lives: 238 to red balls, 168 to Coily, 119 to side
  walkers and 35 by hopping off. In practice 1,087: 404, 336, 289 and 58. The purple ball that
  Coily hatches from counts as Coily.
- **Round 7 is open.** That is level 2 round 3. In the final test 91 games cleared round 6, 59 round 7
  and 28 round 8. In practice round 7 took 264 of the 1,087 lives, more than any other round.
- **Level 3 is open.** There a finished cube comes undone when he lands on it again. Of the 28 games
  that got there, 4 cleared its first round and 1 the second. The planner has trouble too: started
  there, it cleared 3 of 6 rounds in 900 choices and stalled on the others.
- **Correction rounds helped on level 2.** In each, the copy played about 80% of the games while
  the planner said what it should have done. Each row is 100 games on seeds 63000-63099, which
  were also used to choose between copies:

  | copy | rounds a game | level 1 | level 2 | score |
  |---|---:|---:|---:|---:|
  | planner's games only | 6.15 | 100 | 6 | 30,921 |
  | + round 1 (58 games) | 6.57 | 98 | 27 | 36,280 |
  | + round 2 (40 games) | 6.84 | 97 | 40 | 40,913 |

  ```sh
  uv run python scripts/plan_games.py --game qbert --seeds 265000-265039 --out data/qbert_r2 \
    --policy checkpoints/qbert/copy1.pt --policy-share 0.8 --max-steps 8000 --workers 6
  uv run python scripts/pretrain.py --game qbert \
    --examples data/qbert_plans data/qbert_r1 data/qbert_r2 \
    --holdout 610{0..9}5 264005 264020 264035 264050 265005 265015 265025 265035 \
    --updates 12000 --batch 1024 --learning-rate 1e-3 --weight-decay 0.01 \
    --out checkpoints/qbert_best.pt
  uv run python scripts/eval_policy.py --game qbert --policy checkpoints/qbert_best.pt \
    --seeds 63200-63399 --sticky-action-prob 0.25 --start-delay-max-frames 30 \
    --max-steps 8000 --workers 6
  ```
- **The speech is wrong, on purpose.** MAME will not start Q*bert without the ROM inside
  its speech chip, which has no authorized source. The game file asks for a blank stand-in
  (`[[blank_roms]]`), which the bridge makes in its own temp folder. The program that runs the
  game does not use that ROM. You still need your own `qbert` set.
- **What the RAM map covers:** score, lives, level and round, the colour of all 28 cubes and
  the target, the discs, Q*bert's cube and hop timer, and ten enemy slots with kind and
  position.
- **The game has almost no luck.** Its random number starts the same every game, so the
  same moves meet the same enemies. Sticky actions and the start delay provide the variety.
- **There is no kill screen in the round counter.** After level 9 round 4 level 9 repeats.
- **Not done:** no text view, no reinforcement learning, and the reward weights are untested.

## BurgerTime (environment only)

`games/btime.toml` plays BurgerTime in `KillscreenEnv` with `pixels` and `pixels+ram`. No agent
has been trained on it. A random policy scores 98 ± 35 over 20 games and never clears a level.

- **What the RAM map covers:** score, lives, level, pepper, the kind, place and fall of every
  burger piece, six enemy slots with kind, place, stun time and direction, the bonus food, and
  the floors and ladders of the level.
- **The game has no luck.** The same moves meet the same enemies. Sticky actions and the start
  delay provide the variety.
- **There is no hard kill screen.** Six layouts repeat, and level 28 is where the enemies reach
  full speed. After level 255 the counter goes back to 0. These levels were reached by writing
  to memory, not by playing.
- **Not done:** no BurgerTime view for `obs_mode`, no planner, no text view, and the reward
  weights are untested. Which parts of a piece were already walked on shows only in the pixels.

## Donkey Kong Jr. (environment only)

`games/dkongjr.toml` plays Donkey Kong Jr. in `KillscreenEnv` with `pixels` and `pixels+ram`. No
agent has been trained on it. A random policy scored 0 in all 20 games.

- **What the RAM map covers:** score, lives, level, screen, bonus, Junior and what he holds, and
  the place of every snapjaw, bird, egg, spark, platform, rope, vine, key and fruit.
- **Four screens.** Three end when Junior reaches the key at the top. On the fourth he pushes
  six keys up their chains, and the level goes up. Level 1 has two of the screens, levels 2
  and 3 have three, later ones all four.
- **It has a kill screen, by its code.** At level 22 the bonus counter wraps. With that level
  written into memory, the first screen gave too little time; the others were not tried.
- **Not done:** no view of its own for `obs_mode`, no planner, no text view, and the reward
  weights are untested. Only the first screen was cleared in play, once.

## Frogger (environment, planner and agent)

`games/frogger.toml` plays Frogger in `KillscreenEnv` with `pixels`, `pixels+ram` and two views of
its own, `obs_mode="frogger"` and `"frogger_ahead"`. In a final test on 100 games it had never
played (Dec 23, 2026, seeds 78000-78099, run once), the agent cleared level 15 in 70. The mark set
beforehand was 50. All 100 games cleared levels 1 to 9. The games stop once level 15 is cleared, so
the test does not say how far the agent can get.

The agent copied a planner that reads the game's memory. It also plays from a view made from that
memory, not from the screen. **The view looks ahead by the game's fixed rules, as a planner does:**
where each hop lands, how long the frog can stay there, and what waiting and each hop are worth 100
frames on. It holds no luck still to come: not when a snake or the otter will appear, nor which bay the
next crocodile or fly will take. It does know things a player cannot see exactly: when the turtles
will dive, when each lane moves next, where a snake on a log will turn, and a bay crocodile that is
no longer drawn after a frog dies. No reinforcement learning was used. A random policy scores
19.5 ± 2.1 over 20 games and never leaves the road.

The first agent (Dec 23, 2026, seeds 66000-66099) sees less far and learned from games that stop after
level 4. In its final test it cleared levels 1 to 3 in 100 of 100 games and level 4 in 99. Played to
game over, it usually ended on level 5 (below).

- **The final test, level by level.** Seeds 78000-78099 from level 1, sticky actions 0.25, start delays of
  0-30 frames, at most 30,000 choices (the longest game took 6,734):

  | level | games that reached it | games that cleared it | frogs lost | to what |
  |---|---:|---:|---:|---|
  | 1 to 4 | 100 | 100 | 10 | snakes 6, water 2, otter 2 |
  | 5 | 100 | 100 | 21 | snakes 7, traffic 6, water 6, time 1, carried off 1 |
  | 6 to 9 | 100 | 100 | 11 | traffic 4, snakes 3, water 2, carried off 2 |
  | 10 | 100 | 88 | 92 | water 48, traffic 21, carried off 7, bank 6, snakes 4, otter 3, time 2, river crocodile 1 |
  | 11 to 14 | 88 | 86 | 16 | water 4, traffic 4, snakes 4, otter 3, carried off 1 |
  | 15 | 86 | 70 | 53 | water 28, traffic 19, bank 2, snakes 2, time 1, carried off 1 |

  It scored 58,631 ± 728 and lost 203 frogs. Level 10 costs the most. Levels 5, 10 and 15 share the
  fifth lane layout and cost 166 of the 203. Of the 30 games that did not clear level 15, 16 ended on
  level 15, 12 on level 10 and one each on levels 12 and 13. 26 games lost no frog at all.

  Just before it, on seeds 68000-68099 stopped after level 4, the agent cleared level 4 in 100 of 100 and
  lost 13 frogs. One practice game (seed 990060) was played to game over: it ended on level 15 with
  61,030 points.
- **What the RAM map covers:** score, lives, level, time left, the frog and its hops, every
  car, log and turtle with its lane's speed, the diving turtles' clocks, the crocodiles, both
  snakes, the otter, the fly, the lady frog and the five home bays.
- **Use `frame_skip=5`.** A hop takes 10 frames, and the same direction needs a release before
  it works again.
- **Levels 1 and 2 have no luck in them.** Snakes and the otter, from level 3, use random
  numbers that start the same after every boot. Sticky actions and the start delay provide the
  variety.
- **No kill screen was found.** With the level written into memory, the planner played from 253
  through 255, 0 and on to 4, where it was stopped. After level 255 the counter shows 0. The score
  has five digits and goes from 99,990 to 0.
- **It does not keep getting harder.** By the code, the chance of a snake or the otter grows up to
  level 15, drops to almost nothing at 16 and grows again, over and over every 32 levels. In 6,000
  frames on each written level, the otter was out 96% of the time on 15, 9% on 16, 85% on
  47 and 1% on 48. Five lane layouts repeat, and the lane speeds follow a list that does not look at
  the level. So Frogger has no last level to aim for.
- **One decision per hop.** With `until_ready=True` a step lasts until the frog can hop again:
  10 frames for a hop, 5 for waiting, and all of a death or a trip home.
- **The planner clears level after level.** `killscreen.frogger_planner` works out where every
  lane will be, then the chance to get home from every place and time, sticky actions included.
  On seeds 64000-64019, which were also used to find its faults, it cleared levels 1 to 5 in 20
  of 20 games, where they were stopped, and lost 6 frogs for 500 brought home. On seeds
  65000-65099, played to the end of level 4, it cleared all four levels in 100 of 100 games and
  lost 7 frogs for 2,000 brought home (4 to snakes, 2 to the otter, 1 to traffic).
  It reads the game's memory, so this is a teacher's result, not an agent's.

  ```sh
  uv run python scripts/plan_games.py --game frogger --seeds 65000-65099 \
    --out data/frogger_plans --workers 2
  ```
- **The first agent's whole games end on level 5** (Dec 23, 2026). In 40 games played to game over on
  seeds 68300-68339, none cut short, it ended on level 5 in 35. The median is 5, the best 10 (two
  games) and the lowest 4. It scored 19,265 ± 751 on average, 36,800 at best, and lost 124 frogs:

  | level | games that reached it | frogs lost | to what |
  |---|---:|---:|---|
  | 1 | 40 | 0 | |
  | 2 | 40 | 1 | water |
  | 3 | 40 | 8 | water 5, traffic 1, carried off 1, river crocodile 1 |
  | 4 | 40 | 9 | water 3, traffic 2, snake 1, bay crocodile 1, carried off 1, time 1 |
  | 5 | 39 | 98 | traffic 45, time 27, water 22, snake 2, otter 1, carried off 1 |
  | 6 to 10 | 4 | 8 | time 4, water 1, traffic 1, carried off 1, river crocodile 1 |

  It learned from games that stop after level 4, so it had never seen the fifth lane layout. That
  layout is the trouble, together with the lane speeds most games have by then. With the level and
  the speeds written into memory (10 games each), it cleared level 5 in 0 at those speeds and in 8
  at the speeds a game starts with. At those same later speeds it cleared level 6 in 10 and level 9
  in 9.
- **On to level 15** (Dec 23, 2026). Snakes and the otter are most frequent on level 15, so that is
  where the tests stop. The planner cleared level 15 in 20 of 20 games on seeds 79000-79019. The
  copy learned from 48 planner games to the end of level 15, then from three more correction rounds,
  in which lost frogs were given back (`--keep-lives`) so that every game reached the late levels.
  Each row is 100 games from level 1 on seeds 76000-76099, which chose between the copies:

  | copy | level 5 | level 10 | level 15 | frogs lost |
  |---|---:|---:|---:|---:|
  | the first agent | 15 | 0 | 0 | 315 |
  | + planner's games to level 15 | 59 | 14 | 1 | 358 |
  | + round 1 | 93 | 59 | 24 | 341 |
  | + round 2 | 94 | 58 | 32 | 325 |
  | + round 3 | 98 | 71 | 42 | 300 |

  On 100 games it was not chosen on (seeds 77000-77099) the last copy cleared level 4 in 100, level 5 in
  97, level 10 in 64 and level 15 in 46, and scored 52,445 ± 1,194. No game was cut short.

  Levels 5, 10 and 15 share the fifth lane layout and cost it 190 of the 286 frogs it lost there. In
  round 3, 219 moves on those levels threw away more than a tenth of the chance to get home. 142 were
  hops the view rightly called safe to land, but with a much worse way on from there. The view shows
  where a hop lands and how long the frog can stay, not which hops are left after it.
- **Seeing what a hop leads to** (Dec 23, 2026). `obs_mode="frogger_ahead"` adds ten values to that
  view: what waiting and each hop are worth 100 frames on, and how far each is off the best. They come
  from a short version of the planner's own table and the same fixed rules, so the agent leans on
  look-ahead, and none of the luck still to come is in them. On a busy machine a view step takes
  7.8 ms of CPU on average, against 2.0 without them.

  Two copies were trained from scratch with these values on the games already recorded. Both beat the
  old copy on the same 50 games (seeds 74000-74049), which also chose the second:

  | copy | level 5 | level 10 | level 15 | frogs lost |
  |---|---:|---:|---:|---:|
  | without the new values | 48 | 35 | 24 | 148 |
  | with them, first | 49 | 42 | 38 | 93 |
  | with them, second | 50 | 45 | 39 | 92 |

  On 200 more games that chose nothing (seeds 75000-75199) the second cleared level 4 in 200, level 5
  in 199, level 10 in 167 and level 15 in 145 (72.5%, standard error 3.2), and scored 57,701 ± 629. Of the
  406 frogs it lost there, 290 fell on levels 5, 10 and 15 (49, 160 and 81): 145 to the water, 83 to
  traffic and 62 in other ways. Level 10 was the hardest there: 31 of the 198 games that reached it ended there.

  These are practice results; the final test is above. Two things were left out to save time, not because
  of a result: the old copy on the 200 games, and a correction round with the new values.

  ```sh
  uv run python scripts/plan_games.py --game frogger --seeds 257000-257035 --out data/frogger_r3 \
    --policy checkpoints/frogger/copy2.pt --policy-share 0.8 --keep-lives --stop-after-level 15 \
    --max-steps 20000 --workers 6
  uv run python scripts/pretrain.py --game frogger --frogger-view frogger_ahead \
    --examples data/frogger_plans data/frogger_r1 data/frogger_r2 data/frogger_r3 \
    --holdout 65000 251000 256000 257000 --updates 20000 --batch 1024 --learning-rate 1e-3 \
    --weight-decay 0.01 --seed 2 --out checkpoints/frogger/ahead.pt
  uv run python scripts/eval_policy.py --game frogger --policy checkpoints/frogger/ahead.pt \
    --seeds 75000-75199 --stop-after-level 15 --max-steps 30000 --sticky-action-prob 0.25 \
    --start-delay-max-frames 30 --workers 6
  ```
- **The first agent's final test.** On seeds 66000-66099, stopped after level 4 with sticky actions 0.25
  and start delays of 0-30 frames (marks set beforehand: 60 for level 1, 30 for level 2), it scored 16,864 on average and lost 36 frogs: 10 to the water, 10 to
  snakes, 7 to traffic, 5 carried off the screen, 3 to the otter and 1 to a river crocodile.
- **Its practice games.** On seeds 68100-68299, stopped after level 4 with sticky actions 0.25
  and start delays of 0-30 frames, it cleared levels 1, 2 and 3 in 200 of 200 games and level 4 in
  199. It scored 16,871 ± 26 and lost 58 frogs in all: 16 to the water, 15 to snakes, 9 to the
  otter, 9 to traffic, 8 carried off the screen and 1 out of time.
- **Correction rounds did most of the first agent.** In each, the copy played about 80% of 100 games while the
  planner said what it should have done. Each row is 100 games on seeds 68000-68099, which were
  also used to choose between copies:

  | copy | level 1 | level 2 | level 3 | level 4 | frogs lost |
  |---|---:|---:|---:|---:|---:|
  | planner's games only | 94 | 64 | 16 | 0 | 300 |
  | + round 1 | 100 | 100 | 100 | 93 | 79 |
  | + round 2 | 100 | 100 | 100 | 96 | 48 |
  | + round 3 | 100 | 100 | 100 | 99 | 31 |

  The first copy waited where it should have retreated, which the planner's own games hardly show.
  Between the first two rows a fault in the planner was mended too, so not all of that step is the
  round's. A round is recorded and learned like this:

  ```sh
  uv run python scripts/plan_games.py --game frogger --seeds 251000-251099 --out data/frogger_r1 \
    --policy checkpoints/frogger/copy0.pt --policy-share 0.8 --workers 6
  uv run python scripts/pretrain.py --game frogger --examples data/frogger_plans data/frogger_r1 \
    --holdout 65000 65050 251000 251050 --updates 6000 --batch 1024 --learning-rate 1e-3 \
    --weight-decay 0.01 --out checkpoints/frogger/copy1.pt
  uv run python scripts/eval_policy.py --game frogger --policy checkpoints/frogger/copy1.pt \
    --seeds 68000-68099 --stop-after-level 4 --sticky-action-prob 0.25 \
    --start-delay-max-frames 30 --workers 6
  ```
- **Known gaps.** The game does not read the stick while the frog is under a filled bay. The planner
  first counted such a press as waiting, and the first copy learned to press there; that is
  mended. Two are left. Pressing the direction the stick still holds takes 10 frames, and the
  planner counts 5. And a wait with a snake near was sometimes called safe when it was not: 7 of the
  frogs lost to snakes while recording the last round ended that way.
- **Not done:** no text view, no reinforcement learning, and the reward weights are untested.

## Centipede (environment only)

`games/centiped.toml` plays Centipede in `KillscreenEnv` with `pixels` and `pixels+ram`. No
agent has been trained on it. A random policy scores 3,239 ± 295 over 20 games and clears the
first wave in 4 of them.

- **It is played with the trackball.** An action turns the ball a fixed number of counts
  before every frame. Four counts move the shooter 2 pixels a frame.
- **What the RAM map covers:** score, lives, the shooter and its shot, the 12 centipede pieces,
  the spider, the flea or scorpion, and all 870 tiles that can hold a mushroom.
- **The game has real luck.** Its random numbers come from the sound chip, so the moment the
  player moves changes what comes next.
- **There is no kill screen in the program.** The centipede gets shorter as the waves go on and
  starts again at 12 pieces. This was read in the program; the furthest a game got was wave 17.
- **Not done:** no Centipede view for `obs_mode`, no planner, no text view, and the reward
  weights are untested.

## Ms. Pac-Man (environment only)

`games/mspacman.toml` plays Ms. Pac-Man in `KillscreenEnv` with every Pac-Man view: `pixels`,
`pixels+ram`, `maze` and `text`. No agent has been trained on it. A random policy scores
653 ± 52 over 20 games and never clears a level.

- **An earlier Pac-Man agent already plays it.** `maze3.pt`, which never saw this game, scores
  6,504 ± 428 over 20 games (seeds 63000-63019), clears level 1 in all of them and level 2 in
  10. One game reached level 5.
- **Four mazes.** The maze view follows the game from one to the next.
- **The ghosts are less predictable than Pac-Man's.** Two of them wander at random at the start
  of each life, and one frame of delay changes their paths.
- **It has a kill screen of sorts.** In MAME the machine restarts itself some time after level
  133. This was reached by writing to memory, not by playing. The episode ends there, with the
  score and level of the step before.
- **Not done:** the maze view does not show the fruit, and the reward weights are Pac-Man's,
  untested here.

## Known limitations

- **The kill screen is far off.** In its final test the best Pac-Man agent cleared level 2 in 95 of
  100 games, level 5 in 40 and level 7 in 5, and none cleared level 8. In 300 practice games 9 did, and
  ended on level 9. Level 256 takes 255 of them.
- **Parts of it only fit Pac-Man and Ms. Pac-Man.** The environment, screen views, rewards
  and PPO work from any game file. The maze view, text view and planner need a tilemap maze
  with dots and ghosts, and use Pac-Man's field names.
- **Greedy vs sampled policy.** Early checkpoints had a degenerate greedy policy
  (always `noop`); the gate evaluates greedy play, so soft policies look worse
  than they sample. The current champion is not degenerate, but the effect is
  worth watching.
- **Older gates compared single games.** Pac-Man reports for `ppo_pixels_ram*`
  ran with no randomness, so a lucky route could win or keep a promotion. The
  gate now plays with sticky actions and start delays on, so each seed is a
  different game.
- **Donkey Kong runs are not fully repeatable.** With all randomness off the seed
  should not matter, but episode length still varies. In Donkey Kong Jr.,
  Centipede and Ms. Pac-Man a seed often plays differently after a reset too, and a Q*bert
  seed can differ slightly. The same seeds in the same order in a new process repeat exactly.
- **Recordings do not cover the trackball.** `import_recordings.py` cannot read Centipede games,
  and `eval_policy.py --record` refuses them.
- **Vector scaling is limited by AsyncVectorEnv IPC**, not by MAME.
- **MAME version pinning.** The Lua API is not stable across MAME releases; the
  bridge is verified on 0.289.
- **Flywheel's gate metric is action agreement, not gameplay.** The per-row
  command scorer cannot run an episode; `scripts/gameplay_eval.py` is the
  gameplay number.
- **One-player, default DIP switches only.** Pac-Man lives (3), bonus life
  (10,000), and level timings assume MAME defaults.
- **Pac-Man RAM map** is verified on the `pacman` set on MAME 0.289; the
  `puckman` parent set should behave identically but was not tested separately.

## Adding a new game

1. Put the ROM set in `$KILLSCREEN_ROM_PATH` (parent set too if the game is a
   clone). Check `mame -version` and read the Lua docs for that version.
2. Discover the machine through the bridge: list `manager.machine.ioport.ports`
   fields and `manager.machine.screens` dimensions/rotation (see
   `CLAUDE.md` for the 0.289 API notes).
3. Find the RAM map. Cross-check public disassembly notes if they exist, then
   verify every address empirically through `MameBridge` (watch values change
   during play, e.g. with a small bot script). Record encoding (binary/BCD, byte
   order, complement) and evidence.
4. Write `games/<name>.toml`: `[game]` (set, `screen_rotation`, `level_offset`
   for 0- vs 1-based level RAM), `[start]` sequence, `[inputs]`, `[[actions]]`,
   `[ram]` fields, `[[ram_records]]` for strided record arrays (barrels,
   fireballs), `[[ghosts]]` (if any), `[reward]` (score/dot/ghost/death/level
   terms, `dot_distance_scale` (paid per tile closer to the nearest dot, needs
   `[text]`), plus optional potential-based shaping via `potential_field` and
   `potential_scale`), `[[done]]`, and `[text]` for LLM distillation.
   `[[blank_roms]]` stands in for a device ROM nobody can supply, if the game runs without
   it. If the random start delay changes nothing after the start press,
   `[start].delay_before_start = true` spends it before.
   For a trackball or dial, `[axes]` names its field and an action's `axes = { roll_x = 4 }`
   turns it by that many counts before every frame.
   A RAM field can also have `mask` (picks bits out of a status byte), `add` (a number added
   before wrapping at the field's size, for a counter that ends at 0xFF) and `complement`
   (what to subtract the value from: a number, or a table `{ field, values, repeat }` that
   looks it up by another field). `{ sum = [...] }` adds up fields, each with an optional
   `weight`. `[counters]` adds state the game does not keep: how often a condition has become
   true. `[[broken]]` is like `[[done]]` for a machine that has stopped running the game: the
   step that sees it is thrown away, and the episode ends on the step before with no reward.
   `killscreen.game.load_game` validates it.
5. Add tests: loader validation, a live integration test that decodes the start
   state (see `tests/test_pacman_def.py`), and a text render test.
6. Run `scripts/smoke_random.py`-style checks, `scripts/check_reward.py --game <name>`, then
   `scripts/train_ppo.py --game <name>`.
7. Add the game to the results site: a page in `docs/`, a card on `docs/index.html` and a
   link in the navigation of every page (see "Results site" in `CLAUDE.md`).

Everything game-specific should be data in the TOML. If the format or core
falls short, fix the format instead of special-casing the game.

## License

MIT
