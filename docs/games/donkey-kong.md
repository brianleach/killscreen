# Donkey Kong (second game)

In live MAME the best player clears level 3 in **66 of 200 full games** it had never played (Dec 30,
2026), starting from level 1, and level 4 in 6. It is six nets saved as one checkpoint
(`checkpoints/dkong_level3_conv.pt`): one for level 1's barrels, one for the barrels of later
levels, one for the conveyors, one for the elevators, one for level 1's rivets and one for the
rivets of later levels. The conveyor net is now `checkpoints/dkong_nets/dkong_conveyors_l345.pt`
([The conveyor net for levels 3 to 5](#the-conveyor-net-for-levels-3-to-5-dec-30-2026)). The level
and the screen decide which net plays. All six play from views made from the game's memory, not
from the screen. The previous best player, with the old conveyor net, cleared level 3 in 61 of
200 and level 4 in 5 on seeds 183000-183199.

| final test, seeds 460000-460199, run once | reached | cleared | lives lost there |
|---|---:|---:|---:|
| level 1 barrels | 200 | 194 | 91 |
| level 1 rivets | 194 | 186 | 78 |
| level 2 barrels | 186 | 180 | 72 |
| level 2 elevators | 180 | 178 | 25 |
| level 2 rivets | 178 | 161 | 99 |
| level 3 barrels | 161 | 138 | 98 |
| level 3 conveyors | 138 | 117 | 83 |
| level 3 elevators | 117 | 97 | 42 |
| **level 3 rivets** | 97 | **66** | 73 |
| level 4 barrels, first time | 66 | 41 | 81, both times together |
| level 4 conveyors | 41 | 28 | 23 |
| level 4 barrels, second time | 28 | 15 | in the 81 above |
| level 4 elevators | 15 | 14 | 2 |
| **level 4 rivets** | 14 | **6** | 12 |
| level 5 barrels, all times | 6 | 1 | 6 |
| level 5 conveyors | 1 | 0 | 1 |

It scored 39,809 on average and 89,400 at best. Every game of this test and of the practice below is in
[`reports/dkong_level3_conv_full_games.json`](../../reports/dkong_level3_conv_full_games.json), with its
seed and the nets' hashes.

- **The new conveyor net is the change.** On 200 fresh practice games (seeds 450000-450199, a new
  MAME process for every game), it cleared level 3's conveyors in 124 of 143 arrivals against 111
  of 143 for the old net, and lost 66 lives there against 98. Over whole games the gain is not
  shown: level 3 was cleared in 62 of those 200 games against 57, and level 4 in 5 against 6. The final
  test gave 66 level 3 clears against 61 before and 6 level 4 clears against 5. All are within chance.
- **Level 3 is cleared in about 1 of 3 games.** Practice on seeds 450000-450199 gave 62 of 200 and
  the final test 66 of 200, together 128 of 400.
- **Level 4 is still the wall.** Its rivets were cleared in 6 of 14 arrivals and its barrels in 15
  of 28 second visits in the final test. The old player's practice games before its test, 200 on
  seeds 410000-410199, gave 42 on level 3 and 5 on level 4.
- **Level 1 is cleared in about 93 of 100 games.** The final test gave 186 of 200, and practice 188.
- **On the elevators and conveyors, hand-written rules and forecasts do much of the work.** The nets
  are given what those work out (see [The elevator screen](#the-elevator-screen) and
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
    --conveyors checkpoints/dkong_nets/dkong_conveyors_l345.pt \
    --elevators checkpoints/dkong_nets/dkong_elevators_crossing.pt \
    --rivets checkpoints/dkong_rivets/rivets3_best.pt \
    --later-rivets checkpoints/dkong_rivets/dkong_later_rivets.pt --out checkpoints/dkong_level3_conv.pt
uv run python scripts/eval_policy.py --game dkong --policy checkpoints/dkong_level3_conv.pt \
    --seeds 410000-410005 --sticky-action-prob 0.25 --start-delay-max-frames 30 \
    --max-steps 30000 --workers 6
```

The 200-game tests were played by a scratch script that starts a new MAME process for every game,
with the same settings. On these six seeds `eval_policy.py` gave the same average score and number
of steps for one policy. `eval_policy.py` plays each worker's seeds in one MAME process, so changing
a policy can change the games of later seeds in that worker even on screens the policy does not
play. Compare two policies with a new MAME process for every game.

## The four-net player (Dec 23, 2026)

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

## The net for later barrels (Dec 23, 2026)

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

The second and third barrel screens of levels 4 and 5 were measured later, direct starts with three
lives on seeds 452000-452299: level 4's second visit cleared 86 of 100, and level 5's second and
third visits cleared 81 and 77 of 100
([every game](../../reports/dkong_later_barrel_visits_direct_starts.json)). Levels above 5 were not measured. Most lives go to rolling
barrels and to barrels on or just off a ladder.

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

## The elevator screen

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

## Level 4's elevators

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

## The conveyor screen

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

## The conveyor net for levels 3 to 5 (Dec 30, 2026)

The old conveyor net was trained on level 3 alone. A new one was trained on all three conveyor
levels, 80 planner games on each with `--hide-luck` and the old net playing 80% of the steps:

```sh
uv run python scripts/plan_games.py --game dkong --conveyor-level 3 --hide-luck \
    --policy checkpoints/dkong_nets/dkong_conveyors.pt --policy-share 0.8 \
    --seeds 435000-435079 --out data/dkong_plans/conveyors_L3_r1 --workers 8
uv run python scripts/plan_games.py --game dkong --conveyor-level 4 --hide-luck \
    --policy checkpoints/dkong_nets/dkong_conveyors.pt --policy-share 0.8 \
    --seeds 435100-435179 --out data/dkong_plans/conveyors_L4_r1 --workers 8
uv run python scripts/plan_games.py --game dkong --conveyor-level 5 --hide-luck \
    --policy checkpoints/dkong_nets/dkong_conveyors.pt --policy-share 0.8 \
    --seeds 435200-435279 --out data/dkong_plans/conveyors_L5_r1 --workers 8
uv run python scripts/pretrain.py --game dkong --conveyor-screen \
    --examples data/dkong_plans/conveyors_L3_r1 data/dkong_plans/conveyors_L4_r1 \
    data/dkong_plans/conveyors_L5_r1 --shares 1 1 1 \
    --holdout 435006 435016 435026 435036 435046 435056 435066 435076 \
    435106 435116 435126 435136 435146 435156 435166 435176 \
    435206 435216 435226 435236 435246 435256 435266 435276 \
    --out checkpoints/teach/dkong_conveyors_l345.pt --updates 6000 --batch 1024 \
    --learning-rate 1e-3 --weight-decay 0.01
```

The held-out loss was best at update 600 (0.4123, action accuracy 87.4%) and rose after that, so the
saved net is that best actor. Direct starts with three lives on fresh seeds 437000-437299, one MAME
process per game:

| conveyor level | old net cleared | new net cleared | old lives lost | new lives lost |
|---|---:|---:|---:|---:|
| 3 | 93/100 | 93/100 | 69 | 73 |
| 4 | 85/100 | **90/100** | 96 | 81 |
| 5 | 76/100 | **84/100** | 118 | 100 |

In 200 full games on fresh seeds 450000-450199 with a new MAME process for every game, the joined
player with the new net cleared level 3's conveyors in 124 of 143 arrivals against 111 of 143 for
the old net, and lost 66 lives there against 98. It cleared level 3 in 62 games against 57 and level 4
in 5 against 6, both within chance. The new net is
`checkpoints/dkong_nets/dkong_conveyors_l345.pt`; the old one remains in the checkpoint of the
previous best player. The direct starts are in
[`reports/dkong_conveyors_direct_starts.json`](../../reports/dkong_conveyors_direct_starts.json).

## The net for later rivets (Dec 24, 2026)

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

A later PPO run on Dec 30, `dkong_later_rivets_l45`, added 100 arrivals and 61 saved starts from
levels 4 and 5 (seeds 432000-432199, starts on 434000-434129) and trained for 2M steps from this net
at lr 3e-5. It did not clearly improve it: on the 100 seeds 432000-432199 it cleared level 4's
rivets in 82 games against 81, and level 5's in 69 against 73, and its level 4 losses were 94 to
fireballs and 16 to gaps against 116 and 7
([every game](../../reports/dkong_later_rivets_l45_direct_starts.json)). The old net was kept.

## The rivet net (Dec 23, 2026)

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

## The barrel net (Dec 22, 2026, evening)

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

## The first agent (Dec 22, 2026, morning)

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

## The rivet screen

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

## Headless simulator full playthrough

The clean-room Rust simulator (`sim/dkong/`) can play a full game from level 1 through the
kill screen with scripted Python controllers, not a learned agent. `killscreen.dkong_sim_play`
drives `PySim` across screens, swapping in the runtime scene for each screen, level and
position. One verified run reached level 22 and game over after 254,150 frames and 116 screen
transitions, score 722,300: one death on level 12 rivets and three level-22 bonus-timeout
deaths at frames 251808, 252832 and 253856. This is a simulator playthrough, not a live MAME
playthrough.

Two things make it easier than the real game. The simulator's barrel screens have no fireballs and
no hammers, at any level. And the controllers look ahead by cloning the simulator, random numbers
included, so they try each plan against exactly what will happen next, which no player can do.

Caveat: the simulator keeps `rng.idle_loops` fixed, and the driver forces its parity to odd at level 22 or above; with an even byte the barrel throw window closes at half
bonus and the level-22 kill screen would never make its fourth throw or time out. The real
game's idle-loop count changes from frame to frame. The motion tables come from your own ROM
(`KILLSCREEN_ROM_PATH`). Runtime scene data stays under gitignored `data/` or `/tmp`; the command
is in `sim/dkong/validation/README.md`.

## Adding the game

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

## Earlier agents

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

## Training it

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
