# Results (Pac-Man)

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
`maze3` (the copy the run started from, saved separately as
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

## What was tried (to December 21, 2026)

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
- **A planner clears level 2.** The [look-ahead planner](../training.md#training-and-evaluation) played 87 games of up to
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
Donkey Kong number in the
[distillation results](../distillation.md#distillation-results-pac-man-seeds-10000-10002-greedy-max-2000-steps)
and on the [Donkey Kong page](donkey-kong.md). The first agent was also published at 3,980:
that was one game, repeated on every seed because all randomness was off.

## December 23: showing where the ghosts will go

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

## December 23: PPO from starts just before lost lives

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

## December 24: ghosts that turn when the real ones do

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
average under load, where `maze_ahead` took 1.8.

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

## Reproducing the maze-view agent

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

## December 26: the difficulty pointer, routes, and the kill screen

**The difficulty bug.** `start_at` first wrote the level byte at 0x4E13 and the dot counter at
0x4E0E and let the game clear the board. The game also keeps a pointer at 0x4E0A into its
normal difficulty table at 0x0068 (disassembly at 0x0A7C and 0x070E; the table at 0x0796 holds
the speed, blue time, Elroy and ghost-house settings). The level-clear routine advances that
pointer one entry, so every jump started on the difficulty of level 2: Pac-Man 90%, ghosts 85%,
5 seconds of blue time and Elroy at 30/15 dots, while the displayed level and the view's level
tables said level 21. The pointer stops at the table's last entry, 0x14, which levels 21 and up
share. `level_writes` now sets the pointer one entry before the target (0x0067 for level 1, so
the clear wraps it to 0x0068), and `start_at` waits through the intermissions after levels 2,
5, 9, 13 and 17. On level 21 the game now has its real settings: Pac-Man 90%, ghosts 95%, no
blue time, and Blinky hurrying at 120 and 60 dots remaining.

**A deterministic route to the kill screen.** With the corrected difficulty, the planner
(sticky actions off, no start delay) found a 0-death per-frame route for each level 1 to 20 and
a repeating route for level 21. Replaying `L1` through `L20`, then repeating `L21` for the 235
boards from 21 to 255, clears the whole game from boot with no deaths: level 256, 4 lives
(3 plus the 10,000-point extra), score 668,800, and the kill screen's spoiled board (121 dot
tiles and 2 energizers in video RAM). The replay took about two minutes in MAME lockstep. This
is a scripted route, not a learned policy, and it uses sticky actions off and start delay 0;
the route files are ROM-derived and stay in gitignored `data/routes/`. The commands are in
`scripts/pacman_routes.py`: `record` asks the planner for a route at one level and `replay`
plays the routes to level 256. The 1982 books teach the same idea: *How to Win at Pac-Man*
(Consumer Guide), *Break a Million at Pac-Man*, and Ken Uston's *Mastering Pac-Man* list
memorized patterns for boards 1 to 20 and one pattern (the 9-Key or P5 pattern) for boards 21
and up, with cornering, head fakes, zigzags and tunnel trips. The Pac-Man Dossier (Jamey
Pittman) explains the ghost rules behind them: Cruise Elroy, the ghost house dot counters,
Pinky's and Inky's upward-target bug, the no-up zones and the 256th-level fruit-counter
overflow.

**Sticky actions 0.25 at the real level 21.** With the corrected difficulty the planner clears
23 of 42 games at level 21 with sticky actions 0.25 and loses 2.12 lives a board. A copy of 64
such planner games (`maze_turns`, 3000 updates) clears 6 of 100 boards; 1M steps of PPO from
it with `--near-deaths 0.95 --life-loss-ends-return --resume-logit-scale 6` raises that to 15
of 100 (lives lost 2.82 a board). A copy of the deterministic route (4-frame samples, or
per-frame at 60 Hz) and a nearest-neighbour lookup on the route both clear 0 of 100 boards
under sticky actions; the route is brittle to a missed turn. A planner given the route's tile
path as a candidate clears 1 of 1 level-21 game with 2 deaths. A correction round of 64 games
(PPO policy playing 80%, planner labelling) made the copy worse: 10 of 100 boards. A new
`maze_turns_plus` view appends the last action played, exact ghost positions, states and
frightened flags, the raw clocks, dots, level and lives, the Cruise Elroy flags and the ghost
house release counters; its route copy still clears 0 of 100 under sticky actions, since the
route data contains no deviations to learn recovery from. A copy of 64 real level-21 planner
games recorded with it clears 5 of 100 boards, and 1M PPO steps with near-deaths reach 15 of
100, the same as the old view. `maze_turns_fake` adds eight values for out-and-back head
fakes (whether the fake lives and the chance to live the 24-tile run after the reversal); its
planner copy clears 3 of 100 boards and 1M PPO steps reach 16 of 100, within noise of the
old view. **Recovery training.** A sticky-actions curriculum from the `maze_turns` PPO net (1M
steps at sticky 0.15 with near-deaths, best checkpoint at 600k steps) raised level-21 boards
cleared at sticky 0.25 from 15 to 35 of 100 (lives lost 2.61 a board) and at sticky 0.20 from
17 to 45 of 100; at sticky 0.15 it clears 47 of 100. Continuing from that checkpoint at sticky
0.20 or 0.25 made the 0.25 result worse (17 and 24 of 100). The policy is still far from the
1% death rate per board needed for 235 boards. Reaching the kill screen under
sticky actions needs recovery from missed turns that the current views do not show well
enough: the `maze_turns` runs never turn back later, so it cannot value the head fakes the
books use, and its ghost forecast is approximate at the end of a board. The deterministic
route result above is the first kill screen; the early-turn buffering change below reaches
the sticky-actions kill screen.

## December 27-28: headless simulator

A clean-room Rust rules engine for Pac-Man was added under `sim/`, with PyO3 bindings
(`killscreen_sim`), a CLI, a Gymnasium environment (`SimPacmanEnv`) and two route-guided
planners (`SimRoutePlanner` and `RustRoutePlanner`). It runs without MAME for faster recovery
research. Real boards, routes, traces and the runtime frightened-turn table stay in gitignored
`data/` or `/tmp`; the repository ships only the code and synthetic test boards. See
[Headless simulator](../simulator.md) and `sim/validation/README.md`.

Validation against MAME:

- The deterministic full-game route reaches level 256 (kill screen), 0 deaths, 4 lives and
  score 668,800, matching MAME on all compared fields.
- All 21 route traces (levels 1 to 21), the three level-2 fruit traces, the level-5 noop and
  random traces, and the random/sticky traces at levels 1, 5, 10, 15 and 20 match 100% on all
  43 fields. All 21 level-21 policy traces match 100%.
- Level-21 greedy policy evaluation matches MAME on clears, steps and score for all 100 seeds;
  30 lower-level policy seeds (levels 1, 2, 5, 10, 15, 20) match per seed with the runtime
  frightened-turn table.
- The Rust planner played closed-loop against live MAME with sticky actions 0.25 and start
  delay 30: 35/35 clears across levels 1, 2, 5, 10, 15, 20 and 21. A level-20 to 22 chain
  matched 17,778/17,778 states (level 20 5/5, level 21 4/5, level 22 4/4 reached), and a
  level-1 to 10 chain cleared 20/20 levels in two seeds with only intermission substates
  mismatching.

Simulator results before the early-turn buffering change below:

- The Rust planner cleared 100/100 level-21 boards with 0.22 lives lost per board and 79/100
  zero-death boards, far above the learned policy. It relies on a recorded route as a
  candidate, so this is a planner result, not a learned policy. Early-turn buffering below
  lowers this to 0.01 lives lost per board and reaches the kill screen under sticky actions.
- The older learned policy cleared 35/100 level-21 boards with 2.61 lives lost. The
  planner-guided DAgger copy below now clears 98/100 selection seeds with 0.52 lives lost in
  the simulator. A mixed-level checkpoint improves lower levels but regresses level 21.
- Intermission cutscene actor positions and timers are not frame-exact; live play and level
  transitions match MAME. The simulator stops after a level clear, so training and evaluation
  end an episode at the clear. Continued play on the level-256 kill screen is also not
  frame-exact after its first 30 states (see below).

## December 28, 2026: early-turn buffering and the sticky-actions kill screen

On December 28, 2026, the planner reached the Pac-Man level-256 kill screen under sticky
actions 0.25, in the simulator and in a live MAME full-boot run.

**Early-turn buffering.** A sticky repeat costs a turn when the planner changes direction
only at the turn tile. If Pac-Man's current direction can move, and the path's next turn
direction is blocked at the current tile and at every tile before the turn tile, the planner
now requests the turn direction early. Once the action has become that direction, a sticky
repeat repeats the same direction, so the turn is still taken. The Python planner's
`_first_move` and the Rust path rollouts both use this rule. It is skipped when the current
direction is blocked at a wall, or Pac-Man would freeze; `SimPacmanEnv` exposes `pacman_dir`
for the check. On level 21 this cut a clear from about 1,600 steps to about 820 and lowered
lives lost per board from 0.29-0.40 to about 0.01. Rollout batches can also use `--threads`.

**Results.** On level 21, sticky actions 0.25, start delay 0-30:

- Default adaptive planner (common random off, danger threshold 5, trials 5, adaptive
  trials 24), fixed early-turn, seeds 760000-760099: 100/100 cleared, 99 without a death,
  0.01 lives lost per board, mean 822 steps.
- Common random on, always 24 trials, seeds 760000-760099: 100/100 cleared without a death,
  mean 841 steps.
- Full 235-board sticky-0.25 runs from level 21: seed 760200 reached level 256 with 1 death,
  3 lives left, score 656,000, 201,265 steps in 631 s; seed 760203 reached level 256 with
  2 deaths, 2 lives left, score 636,000; seed 760202 failed at level 216 after 3 lives lost
  (levels 127, 200 and 205). So the run is not guaranteed on every seed.
- Full boot run from level 1, seed 760201: reached level 256 with 3 deaths, 1 life left,
  score 699,500, 213,153 steps in 658 s.
- Live MAME, level 21, seeds 720000-720004: 5/5 cleared without a death, mean 816.6 steps,
  and 4,088/4,088 decoded states exact.
- Live MAME chain, levels 21-255, seed 760200: all 235 boards cleared exactly, reached level
  256 with 1 death (level 161), 3 lives left, score 656,000, 201,296 steps. 201,296 of
  201,297 states matched; the one mismatch was at step 31 of the level-256 kill screen
  (Pac-Man x/y and sprite).
- Live MAME full boot, levels 1-255, seed 760201, with `kill_screen_tiles` extracted from
  MAME and `--continue-on-mismatch`: all 255 boards cleared, deaths at levels 29, 119 and
  169, score 699,500 and 1 life at level 256, matching the simulator. Live play on levels
  1-255 matched exactly; the only mismatches were intermission animation substates 32-36.
  Level 256 matched for its first 30 states and then diverged on continued play of the
  garbled kill-screen board (Pac-Man x/y and sprite), the same gap seen in the level-21
  chain.
- A 16-game Rust-planner DAgger round and KL-anchored fine-tune did not improve the learned
  policy: 1/20 clears and 2.9 deaths per board against the base policy's 5/20 and 2.7 on
  seeds 737000-737019. A second 32-game round (seeds 736200-736231) and more fine-tunes also
  failed to replicate any gain. A 500k-step PPO run from `pac21_sticky_best.pt` reached
  24/80 clears on simulator seeds against 18/80 for the base, and 8/20 on MAME seeds
  738010-738029 against 5/20, but the fresh simulator block showed no clear-rate gain and the
  MAME difference is within noise. No learned-policy gain is confirmed.

The deterministic route result remains the cleaner kill screen (sticky off: 0 deaths,
4 lives, score 668,800). The sticky-actions run above is the planner, not a learned policy.
The Pac-Man kill-screen milestone is closed as of December 28, 2026; no further training
is planned in this repository.

**Action-state observation.** `maze_turns_actions` keeps the 150 `maze_turns` values
unchanged and appends 22 values for the buffered/desired direction, the last requested
action, the last played action, whether sticky actions overrode the request, the dot-pause
timer and the cornering source direction. The simulator exposes the first and last two from
`pacman.desired`, `pacman.pause_frames` and `pacman.corner_from`; the wrapper tracks the
requested, played and override values. This is for diagnostics and new checkpoints only:
`maze_turns` and its checkpoints are untouched. `maze_turns_actions_history` appends a
6-step action-history window (280 total) for turn-timing memory; it is a feedforward
alternative to the existing recurrent GRU policy in `killscreen.ppo_recurrent` and is
preferable for planner-copy and DAgger rows because each row stays self-contained.
`maze_turns_actions_history_buffer` appends 20 more values (300 total): for up, down,
left and right, whether the way is blocked at Pac-Man's tile, how many tiles ahead along
his heading it next opens (divided by 32), whether an opening was found within 32 tiles,
whether he reaches it alive, and the chance to live through turning into it there and the
next 24 tiles from that tile. This gives the policy a value for the early-turn buffer
requests that `maze_turns` reports as zeros. Existing views are frozen, and existing
saved rows must be re-recorded because they do not keep the state needed to recompute the
forecast. Details are in [Headless simulator](../simulator.md).

## December 29, 2026: planner-guided DAgger with action history

The planner is used as a teacher, like a strategy guide or expert video. The learned
network still acts alone at evaluation time, with no planner rollouts, labels, routes, or
scripted actions.

We recorded 576 pure early-turn planner games on new training seeds under sticky actions
0.25 and start delay 0-30. All 576 cleared. Each row used the 280-value
`maze_turns_actions_history` view, which adds buffered direction, requested and played
actions, sticky override, pause, cornering, and a 6-step action history to `maze_turns`.
The copy started from the older `pac21_sticky_best.pt` widened with zero weights for the new
inputs. Then 12 DAgger correction rounds followed: the policy played 80% of turns while the
planner labelled every live step, and the copy was retrained on the combined games.

On the reserved selection seeds 800100-800199, greedy, sticky actions 0.25, start delay
0-30, simulator:

| policy | clears | zero-death clears | lives lost | dots | score | steps |
|---|---:|---:|---:|---:|---:|---:|
| older learned baseline `pac21_sticky_best.pt` | 32/100 | 0 | 2.63 | 228.3 | 3,491 | 1,494 |
| pure RL from scratch | 1/100 | 0 | 3.02 | 190.2 | 4,219 | 2,537 |
| planner-guided DAgger round 12 | 82/100 | 44 | 1.09 | 239.2 | 2,615.5 | 956 |

A 500k-step PPO fine-tune from round 12 reached 83/100 selection clears at its 100k
checkpoint with 1.13 lives lost and 38 zero-death clears; later PPO checkpoints collapsed.
It did not clearly reduce lives lost, so round 12 remains the clean-play checkpoint.

**Blocked-direction buffer view and sharper score targets.** We recorded 576 fresh
early-turn planner games on training seeds 840000-840575 with the 300-value
`maze_turns_actions_history_buffer` view; all 576 cleared. The view appends 20 values for
blocked-direction early-turn requests: for each direction, blocked flag, distance to the
next opening, opening found, alive along the straight path, and chance to live after turning.
Eight buffer-view DAgger rounds followed (128 games each, seeds 840600-841927 and
842000-842127; the policy played 80% of turns and the planner labelled every live step).
The round-3 to round-8 recordings cleared 121 to 128 of 128 games. Training used planner
scores as soft targets; the default score temperature was 4.0 dots.

| policy | selection clears, simulator | zero-death | lives lost | dots | score | steps |
|---|---:|---:|---:|---:|---:|---:|
| action-history round 12 (280 values) | 82/100 | 44 | 1.09 | 239.2 | 2,615.5 | 956 |
| buffer round 6, default temperature 4.0 | 88/100 | 54 | 0.86 | 241.2 | 2,636.9 | 967 |
| buffer round 6, temperature 0.5 | 96/100 | 64 | 0.54 | 242.4 | 2,598.5 | 905 |
| **buffer round 6, temperature 1.0 (selected)** | **98/100** | **63** | **0.52** | **242.4** | **2,598.6** | **881** |
| buffer round 6, temperature 2.0 | 90/100 | 62 | 0.67 | 242.0 | 2,595.0 | 899 |
| buffer round 7, temperature 1.0 | 91/100 | 68 | 0.57 | 241.1 | 2,585.5 | 863 |
| buffer round 8, temperature 1.0 | 89/100 | 63 | 0.65 | 241.4 | 2,588.9 | 897 |

The selected checkpoint is `data/checkpoints/pac21_guided_buffer_best.pt` (runtime,
gitignored). On the untouched final-test seeds 800200-800299 it cleared 93/100 boards with
61 zero-death clears and 0.62 lives lost, 241.2 dots and 2,587.6 score. Clear-rate targets
were exceeded (selection 98/100, final test 93/100 against 80/100 and a 95/100 stretch goal),
while lives lost is slightly above the 0.50 target on both blocks. All evaluations are in
the simulator, greedy, sticky actions 0.25, start delay 0-30, with the learned network acting
alone and no planner loaded.

### The same games in live MAME

On December 31, 2026 the selected checkpoint and the one retrained for live MAME (see "MAME-missing
fields" below) each played seeds 955000-955099 twice, once in the simulator and once in live MAME:
level 21, greedy, sticky actions 0.25, start delay 0-30, 100 games each.

| policy | played in | clears | zero-death | lives lost |
|---|---|---:|---:|---:|
| `pac21_guided_buffer_best.pt` (selected) | simulator | 91/100 | 72 | 0.52 |
| `pac21_guided_buffer_best.pt` (selected) | live MAME | 83/100 | 18 | 1.42 |
| `pac21_mame_fallback_best.pt` | simulator | 93/100 | 58 | 0.67 |
| `pac21_mame_fallback_best.pt` | live MAME | 93/100 | 58 | 0.67 |

The 98/100 and 93/100 above are simulator scores. In live MAME the selected checkpoint does worse,
because `games/pacman.toml` does not read three of the values it was trained on. The retrained one
does not use them.

The selection scores of both nets are kept game by game in `reports/pac21_selection_simulator.json`
and `reports/pac21_fallback_selection_simulator.json`. The result files of the final test and of the
four December 31 runs in the table were not kept, so those numbers rest on this page alone until
they are run again:

```sh
KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/eval_mame_learned.py \
    --policy data/checkpoints/pac21_guided_buffer_best.pt --seeds 955000-955099 --levels 21 \
    --sticky 0.25 --delay 30 --workers 5 --out-dir data/eval_mame
uv run python scripts/eval_sim_learned.py --policy data/checkpoints/pac21_guided_buffer_best.pt \
    --board data/sim/board_l21.json --random-directions data/sim/random_directions.npy \
    --seeds 955000-955099 --levels 21 --sticky 0.25 --delay 30 --workers 5 --out data/eval_sim.json
```

Negative results kept for the record:

- Hard-example weighting on the 280-value history view regressed versus round 12. At 50%
  hard share it reached 4/20 diagnostics and 10/20 selection clears; at 15% it reached 14/20
  diagnostics and 16/20 selection.
- A first full-game chain copy used 32 chain teacher games (32/32 cleared levels 1 to 21,
  only 4 lives lost in 452,637 rows) and failed to generalize: 0/20 diagnostics games reached
  level 21, mean level 1.15, and it regressed level 21 to 7/20 clears. More chain data or
  chain DAgger rounds are needed; do not quote the 32-game teacher as a chain policy.
- More buffer DAgger rounds after round 6 and longer fine-tuning did not beat the selected
  checkpoint on selection seeds.

**Full-game chain and ensembles (paused).** With the selected level-21 buffer checkpoint as
a starting point, we recorded 64 full-game chain teacher games on training seeds
851000-851063 with the 300-value view. All 64 cleared levels 1 to 21; 51 lost no life and 15
lives were lost in total. Two targeted chain DAgger rounds followed (32 games per level,
levels 1 to 21 then 1 to 20), and copies were trained with a mix of level-21 and chain data.
On 20 diagnostics chain games from level 1 (sticky 0.25, delay 30):

- zero-shot selected buffer checkpoint: mean highest level 1.5, 0.5 levels cleared;
- chain copy 1 (teacher only): 1.35, 0.35 levels cleared, and level 21 fell to 16/20 clears;
- chain copy 2 (teacher + DAgger 1): 2.15, 1.15 levels cleared; level 21 fell to 10/20;
- chain copy 3 (teacher + DAgger 1 + DAgger 2): 2.25, 1.25 levels cleared; continuing
  training gave 2.20 and 1.20.

Single-level diagnostics for copy 3 cleared levels 1, 2 and 3 in 15/20 each, with 1.6 to
1.75 lives lost per game. A 322-value view adding a level bucket and `dots_remaining` scored
1.6 mean highest level, and chain-only training scored 1.75. Ensembles of the strongest
level-21 checkpoints did not beat the single temp-1.0 checkpoint: temp-1.0 + temp-0.5 +
temp-2.0 reached 96/100 selection clears in the simulator with 0.53 lives lost, and temp-1.0 +
temp-0.5 reached 95/100 with 0.55 lives, against 98/100 and 0.52 for temp-1.0 alone.

A chain model needs near-planner zero-death play on every board to survive 235 boards with
three lives; the current 2-layer MLP on local scalar features is far from that. Training on
Pac-Man is paused after these runs. The next attempt, if reopened, should either use a
spatial board-map network with separate levels 1-20 and 21+ nets and more teacher data, or a
learned policy and value network guiding a small Rust search (AlphaZero/MuZero style), which
is search plus learning rather than a search-free learned policy.

**Post-pause cheap gates (December 29, 2026).** We ran the cheap falsification tests before
any search rewrite.

1. **MAME-missing fields.** The selected checkpoint uses `pacman_desired`,
   `pacman_corner_from` and `pacman_pause_frames`, which `games/pacman.toml` does not read.
   On the same 100 selection seeds, in the simulator:
   - original view: 98/100 clears, 63 zero-death, 0.52 lives lost;
   - live-MAME fallback view (desired replaced by played action, pause and corner zero):
     55/100, 23 zero-death, 1.86 lives;
   - all three zeroed: 0/100, 0 zero-death, 3.00 lives.
   Retraining on the live-MAME fallback view recovered to 91/100 clears, 58 zero-death and
   0.70 lives; the zeroed retrain reached 18/20 clears and 0.75 lives on 20 selection seeds.
   So these fields matter: on these simulator seeds, dropping them costs about 7 clears and 0.18
   lives even after retraining.

2. **Death clustering.** The selected checkpoint and temp-0.5 checkpoint had strongly
   correlated per-seed lives lost: Pearson 0.80 and Spearman 0.87 on selection 100, Pearson
   0.88 and Spearman 0.96 on diagnostics 100. Zero-death overlaps were 60 of 63 and 72 of 75.
   Baseline lives-lost counts were `{0: 63, 1: 24, 2: 11, 3: 2}` on selection and
   `{0: 75, 1: 14, 2: 5, 3: 6}` on diagnostics. Failures are mostly hard seeds or shared
   states, not independent policy-specific traps; the diagnostics failures also show real
   seed-level overdispersion.

3. **Residual MLP capacity.** On the original 1.34M buffer rows with 20k updates from scratch,
   the residual MLP reached 16/20 selection clears, 14 zero-death and 0.75 lives, against
   5/20 clears, 0 zero-death and 2.70 lives for the original MLP from scratch. Residual held-out
   action loss was 0.4798 against 0.4918. It still trails the long-trained selected MLP
   (19/20 clears, 0.45 lives on 20 seeds), so capacity helps optimization but is not a free win.

4. **Spatial grid hybrid.** We recorded a matched 128-game teacher plus 128-game DAgger grid
   dataset (225k rows) with four 31x28 planes (walls, dots, Pac-Man, ghosts) appended to the
   300-value view. From scratch on 20 selection seeds: MLP 0/20 clears, residual 2/20, hybrid
   9/20 with 2 zero-death and 2.05 lives. Fine-tuning 1000 updates from the selected checkpoint
   gave 17/20 clears, 10 zero-death and 0.95 lives for the vector MLP, and 16/20 clears,
   9 zero-death and 1.15 lives for the hybrid. The hybrid did not cut deaths and trained slowly
   (about 75 minutes for 10k updates from scratch). The cheap gate is not passed; a spatial
   grid alone does not fix the tail risk at this data and compute budget.

The ablation views (`maze_turns_actions_history_buffer_mame`, `..._zero`), grid view
(`..._grid`), `--env-obs-mode` evaluation override, residual and hybrid encoders, and the
pretrain options `--buffer-ablation`, `--feature-kind` and `--encoder` are in the codebase for
future experiments. The retrained live-MAME fallback checkpoint is kept as the canonical
deployment prior at runtime `data/checkpoints/pac21_mame_fallback_best.pt` (91/100 selection
clears, 0.70 lives, in the simulator). The L21+ learned-prior plus Gumbel search prototype is
stopped; see [Headless simulator](../simulator.md).

Plain-language definitions are in [Glossary](../glossary.md).
