# Q*bert (environment, planner and agent)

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
