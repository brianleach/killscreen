# Frogger (environment, planner and agent)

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
