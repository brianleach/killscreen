# Training and evaluation

## PyTorch and hardware

The training results in this repo were produced on an AMD Strix Halo GPU with
ROCm (gfx1151). The default `train` group pins a ROCm PyTorch build from AMD's
gfx1151 index for that setup. Train a PPO agent:

```sh
uv sync --group train
uv run python scripts/train_ppo.py --obs-mode pixels+ram --total-timesteps 2000000
uv run python scripts/eval_policy.py --policy checkpoints/pacman_champion.pt --seeds 10000-10019 \
    --video runs/champion.mp4
```

For NVIDIA CUDA or macOS, use a PyTorch build for that platform. With uv,
replace the pinned `torch==...+rocm...` entry in `pyproject.toml` with
`torch>=2.9`, remove the `torch` entry from `[tool.uv.sources]`, and run
`uv sync --group train`. For an NVIDIA GPU, install a CUDA wheel from
https://download.pytorch.org/whl/ if the default wheel does not match your
CUDA version. macOS uses PyPI torch on CPU or MPS. CUDA is not tested yet;
the reference numbers and speed measurements in the docs are from AMD ROCm.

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
[Donkey Kong](games/donkey-kong.md)). `"dkong_wide+dkong_levels+rivets"` is for three nets: level 1
barrels, later barrels and rivets. `obs_mode="elevators"` is for the elevator screen, and with
`"+elevators+rivets"` at the end that net has its turn there too. `obs_mode="conveyors"` and
`"+conveyors+elevators+rivets"` do the same for the conveyor screen. `"+later_rivets"` after any of
these gives the rivets from level 2 up to a net of their own. The best player uses them all:
`"dkong_wide+dkong_levels+conveyors+elevators+rivets+later_rivets"`.

## Heavy jobs take turns

Training, recording planner games and long evaluations each fill the machine, so start them
through `scripts/jobs.py`. It runs one heavy job at a time, in the order they were started, from
whichever checkout:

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
Jobs started without `jobs.py` are not seen. The list and the logs are in `data/jobs/` at the repo root
(`KILLSCREEN_JOBS_DIR` overrides that). Linux only.
