# Donkey Kong Jr.

An agent clears level 1 in 100 of 100, level 2 in 82 of 100, level 3 in 63 of 100 and level 4 in
13 of 100 fresh full games (Dec 31, 2026). It is six nets saved as one checkpoint
(`checkpoints/dkongjr_level4_best.pt`), one for each screen it can play: the jungle, the chains,
the springboard on level 2, the chains from level 2 on, the electric screen, and the springboard
from level 4 on. All six play from views made from the game's memory, not from the screen.

## Results

The final test was run once on 100 games it had never played, seeds 673000-673099. The marks were
set beforehand: level 3 cleared in at least 55 of 100, from the earlier practice count of 65 less
two standard errors rounded down to a multiple of 5, and level 4 cleared in at least 15 of 100. It
cleared level 3 in 63, passing that mark, and level 4 in 13, two short of the level 4 mark. The
earlier five-net player cleared level 3 in 67 of 100 on seeds 668000-668099 (practice 65 of 100 on
667000-667099); its games stopped when level 3 was cleared.

| | final test |
|---|---:|
| games | 100 |
| cleared level 1 | 100 |
| cleared level 2 | 82 |
| cleared level 3 | **63** |
| cleared level 4 | **13** |
| average score | 41,585 |

- **How it was played:** whole games from a normal start, three lives, sticky actions 0.25, start
  delays of 0-30 frames, the likeliest move every time and a new MAME process for each game. The
  final test is seeds 673000-673099.
- **Screens in the final test:** level 1's jungle was reached 100 times and cleared 100, losing 11
  lives; its chains were reached 100 times and cleared 100, losing 11 lives. Level 2's jungle was
  reached 100 times and cleared 82, losing 102 lives; its springboard was reached 82 times and
  cleared 82, losing 11 lives; its chains were reached 82 times and cleared 82, losing 6 lives.
  Level 3's jungle was reached 82 times and cleared 70, losing 70 lives; the electric screen was
  reached 70 times and cleared 63, losing 29 lives; level 3's chains were reached 63 times and
  cleared 63, losing 1 life. Level 4's jungle was reached 63 times and cleared 48, losing 40
  lives; its springboard was reached 48 times and cleared 20, losing 59 lives; the electric
  screen was reached 20 times and cleared 13, losing 12 lives; level 4's chains were reached 13
  times and cleared 13, losing 1 life.
- **Where the lives go:** level 2's jungle took 102 of the 100 final-test games' lost lives and
  ended 18 games; level 3's jungle took 70; level 4's springboard took 59 and ended 28 games;
  level 4's jungle took 40. The electric screen took 41 lives across levels 3 and 4.
- **A random policy** scored 0 in all 20 games.

## The springboard, the later chains and the electric screen

These screens were played by hand-written rules first and then copied by nets.

- **The springboard** (`killscreen.dkongjr_spring_route`, `dkongjr_spring_rules`): the platform,
  the ropes and the birds follow fixed courses read from the game's code. The rules wait for a
  moment from which the platform or a rope carries Junior on, then weigh every way over the vines
  and top floor against the birds and eggs. Its view `jr_springboard` has 119 values, pinned by a
  fixture; most of the vine values are the rules' worth of each move. On direct starts with three
  lives it cleared 200 of 200 on seeds 642000-642199 with 17 lives lost, and the net
  `checkpoints/dkongjr_nets/dkongjr_springboard.pt` cleared 200 of 200 on seeds 647000-647199 with
  24 lives lost (the rules also lost 24 there).
- **The springboard from level 4 on** (`jr_springboard_later`, 119 values): the platform turns at
  111 and 122 instead of 96 and 128, and the first rope at 64 and 99 instead of 58 and 106. The
  bonus timer and bird spawn flag turn every 60 frames; the game fills the first free bird slot
  when the timer's flag is set and the spawn counter, capped at 0x70, is over the level's
  threshold (44 on level 4). The rules wait for the shorter rope's swing to its left side, then
  for the vine to come in reach, and launch from the start floor at x 48. Direct starts with three
  lives: the rules cleared 13 of 20 on seeds 474000-474019 with 28 lives lost; the net
  `checkpoints/dkongjr_nets/dkongjr_springboard_later.pt` cleared 66 of 100 on practice seeds
  671000-671099 (164 lives lost) and 68 of 100 on final-test seeds 672000-672099 (mark 55, 152
  lives lost). The 300 recorded games were seeds 670000-670299, where the rules cleared 177; the
  held-out loss was best at update 9500 (0.0423, 98.7% action accuracy). The new view is last in
  `JR_SCREENS`, so older joined checkpoints keep their turns.
- **The chains from level 2 on** (`dkongjr_later_chains`, `dkongjr_later_view`): level 1's plain way
  rests where the birds' last rows pass, so it clears 0 of 20 tries on level 2's chains. The later
  rules (`later_way`) reckon every way over the next 240 frames backwards against the birds,
  snapjaws and sparks. Their view `jr_later_chains` has 221 values, pinned by a fixture. The rules
  cleared 200 of 200 direct starts on seeds 652000-652199 with 13 lives lost. The net
  `checkpoints/dkongjr_nets/dkongjr_later_chains.pt` cleared 165 of 165 direct starts on seeds
  656000-656164 with 3 lives lost.
- **The electric screen** (`dkongjr_electric_route`, `dkongjr_electric_rules`): Junior climbs the
  side vines and crosses the four electric beams by stretching off a vine and falling onto the
  next one, then jumps to the key vine from the top beam. Five sparks follow fixed rectangles.
  Three blue sparks drop from the top beam through one of four gaps, with even odds at the first
  three gaps and forced at the last; two more enter later. The rules forecast those tracks and
  weigh whole moves against them. Its view `jr_electric` has 162 values, pinned by a fixture. On
  direct starts with three lives the rules cleared 50 of 50 on seeds 663000-663049 with 18 lives
  lost, and the net `checkpoints/dkongjr_nets/dkongjr_electric.pt` cleared 50 of 50 on seeds
  665000-665049 with 21 lives lost.
- **The jungle and chains nets** are the same two nets as before. Their rules and training are
  described below.

The shared look-ahead code is in `killscreen.dkongjr_rules`; the jungle rules use it too, and
their view gives the same values as before.

## Level 1's nets

The first two nets cleared level 1 in **100 of 100** final-test games (seeds 600000-600099) and in
196 of 200 practice games (seeds 630000-630199), so 296 of 300 together. The mark set beforehand
was 95. The old player lost 47 lives in the jungle, 44 to snapjaws, and 47 on the chains: 21 to
snapjaws, 19 to birds and 7 because time ran out. Its average score was 13,127 in the test and
12,741 in practice.

Each net copied a set of hand-written rules. The jungle's rules look about 2.7 seconds ahead and
weigh every way Junior can go against where each snapjaw may be by then, with odds measured in
recorded games. The chains' rules (`plain_walk`) take the shortest way to push all six keys up and
dodge when an enemy will be in the way. Neither uses the game's random number, and neither tries
moves out in MAME.

The nets are not better than the rules they copied. On 200 games each on the same seeds, the
jungle net cleared 199 and lost 35 lives against the rules' 200 and 32 (seeds 619000-619199); the
chains net cleared 199 and lost 28 against the rules' 200 and 28 (seeds 626000-626199).

## What the nets see

Each net plays from a list of numbers worked out from the game's memory, not from the screen:
`jr_jungle` has 96, `jr_chains` 200, `jr_springboard` 119, `jr_later_chains` 221,
`jr_electric` 162 and `jr_springboard_later` 119. Joining them with `+` gives a Dict of the views
and whose turn it is; the later chains, electric and level 4 springboard views come last so older
joined nets keep their turns.

- **The jungle view** already holds what the rules think of each move. It takes about 25 ms for
  each state.
- **The springboard view** holds the rules' worth of each move on the vines, and before them
  whether a jump begun now or a little later lands on the platform or a rope.
- **The later chains view** holds the rules' worth of each move over the next 240 frames.
- **The electric view** holds the rules' worth of each move, plus each spark's place, direction,
  active state and whether it is blue.
- **Not on the screen:** `junior_wait`, the difficulty setting, the level, the clocks of the
  springboard's platform and ropes, the rows the birds will turn into on the chains, and the
  active state of a blue spark between leaving the bottom and coming back at the top.
- **Left out of all six:** the game's random number and which way a snapjaw will turn.

## Commands

Record the rules' games, train a copy and join the nets. Examples come from the ROM, so keep them
under `data/`, which git ignores.

```sh
# the jungle and level 1 chains
uv run python scripts/record_plain.py --screen jr_jungle --seeds 616000-616199 \
  --out data/jr_jungle/plain --random-share 0.2
uv run python scripts/pretrain.py --game dkongjr --jr-screen jr_jungle \
  --examples data/jr_jungle/plain --holdout $(seq 616180 616199) --updates 8000 --batch 1024 \
  --learning-rate 1e-3 --weight-decay 0.01 --out checkpoints/dkongjr_nets/dkongjr_jungle.pt
uv run python scripts/record_plain.py --screen jr_chains --seeds 622000-622299 \
  --out data/jr_chains/plain --random-share 0.2
uv run python scripts/pretrain.py --game dkongjr --jr-screen jr_chains \
  --examples data/jr_chains/plain --holdout $(seq 622270 622299) --updates 8000 --batch 1024 \
  --learning-rate 1e-3 --weight-decay 0.01 --out checkpoints/dkongjr_nets/chains0.pt
uv run python scripts/record_plain.py --screen jr_chains --seeds 623000-623199 \
  --out data/jr_chains/round1 --policy checkpoints/dkongjr_nets/chains0.pt --policy-share 0.5 \
  --random-share 0.1
uv run python scripts/pretrain.py --game dkongjr --jr-screen jr_chains \
  --examples data/jr_chains/plain data/jr_chains/round1 \
  --holdout $(seq 622270 622299) $(seq 623180 623199) --updates 12000 --batch 1024 \
  --learning-rate 1e-3 --weight-decay 0.01 --out checkpoints/dkongjr_nets/dkongjr_chains.pt

# the springboard, the chains from level 2 on, and the electric screen
uv run python scripts/record_plain.py --screen jr_springboard --seeds 643000-643299 \
  --out data/jr_springboard/plain --random-share 0.2
uv run python scripts/record_plain.py --screen jr_later_chains --seeds 653000-653199 \
  --out data/jr_later/plain --random-share 0.2
uv run python scripts/record_plain.py --screen jr_electric --seeds 664000-664299 \
  --out data/jr_electric/plain --random-share 0.2
uv run python scripts/pretrain.py --game dkongjr --jr-screen jr_electric \
  --examples data/jr_electric/plain --holdout $(seq 664280 664299) --updates 8000 --batch 1024 \
  --learning-rate 1e-3 --weight-decay 0.01 --out checkpoints/dkongjr_nets/dkongjr_electric.pt

# the springboard from level 4 on
uv run python scripts/record_plain.py --screen jr_springboard_later --seeds 670000-670299 \
  --out data/jr_springboard4/plain
uv run python scripts/pretrain.py --game dkongjr --jr-screen jr_springboard_later \
  --examples data/jr_springboard4/plain --holdout $(seq 670280 670299) --updates 10000 \
  --batch 1024 --learning-rate 1e-3 --weight-decay 0.01 \
  --out checkpoints/dkongjr_nets/dkongjr_springboard_later.pt

# all six as one player
uv run python scripts/join_nets.py --jr checkpoints/dkongjr_nets/dkongjr_jungle.pt \
  checkpoints/dkongjr_nets/dkongjr_chains.pt checkpoints/dkongjr_nets/dkongjr_springboard.pt \
  checkpoints/dkongjr_nets/dkongjr_later_chains.pt checkpoints/dkongjr_nets/dkongjr_electric.pt \
  checkpoints/dkongjr_nets/dkongjr_springboard_later.pt \
  --out checkpoints/dkongjr_level4_best.pt
```

The springboard and later-chains nets were trained from those recordings with
`pretrain.py --game dkongjr --jr-screen jr_springboard` and `--jr-screen jr_later_chains`; the
scratch scripts that cached the views and ran them are under `data/tools` (`pt2.py`, `pt_later.py`,
`rec_later.py`), and the recorded games are under `data/jr_springboard` and `data/jr_later`. The
electric net used the same kind of view cache; its held-out loss was best at update 8000 (0.0829,
97.5% action accuracy). The exact holdout and update counts of the springboard and later-chains
runs were not kept. `eval_policy.py` plays several games in one MAME process. In this game a seed
played after another often gives a different game than in a process of its own, so whole-game
tests use a new MAME process for each game.

## The game

- **What the RAM map covers** (`games/dkongjr.toml`): score, lives, level, screen, bonus, Junior and
  what he holds, and the place of every snapjaw, bird, egg, spark, platform, rope, vine, key and
  fruit. The springboard's platforms and ropes also expose their direction, tick, count and phase,
  and the later springboard also has the bird spawn counter (0x6AA4) and spawn flag (0x6396).
- **Four screens.** Three end when Junior reaches the key at the top. On the fourth he pushes six
  keys up their chains, and the level goes up. Level 1 has two screens, levels 2 and 3 have three,
  and from level 4 on there are all four.
- **It has a kill screen, by its code.** At level 22 the bonus counter wraps. With that level
  written into memory, the first screen gave too little time; the others were not tried.

## Not done

- The full-game level 4 mark was missed: 13 of 100 final games cleared level 4 against a mark of
  15, while level 3 passed its mark of 55 with 63. Most level 4 losses were on its springboard
  (59), jungle (40) and electric screen (12).
- Only the level 4 springboard was trained on level 4 games; the jungle, later chains and
  electric nets are the same ones used on earlier levels.
- Level 2's jungle still takes most of the lost lives: 102 of the 100 final-test games' lives
  were lost there and 18 games ended there. Level 3's jungle took 70 lives and ended 12 games.
- Each kept net is from one training run. No reinforcement learning and no text view, and the
  reward weights are untested.
- `killscreen.dkongjr_jungle_planner` tries moves out in MAME (`plan_games.py --game dkongjr`). The
  nets did not copy it.
