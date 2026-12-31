# Donkey Kong Jr.

An agent clears level 1 in nearly every game and level 2 in 85 of 100 fresh full games (Dec 31,
2026). It is four nets saved as one checkpoint, one for each screen it can play: the jungle, the
chains, the springboard and the chains from level 2 on. All four play from views made from the
game's memory, not from the screen. Every game that cleared level 2 ended on level 3's electric
screen, which has no net yet.

## Results

The final test was run once on 100 games it had never played, seeds 662000-662099. The mark was set
beforehand from 100 fresh practice games on seeds 661000-661099, which cleared level 2 in 82. The
mark was that count less two standard errors, rounded down to a multiple of 5: 70. It cleared level
2 in 85.

| | final test | practice |
|---|---:|---:|
| games | 100 | 100 |
| cleared level 1 | 100 | 99 |
| cleared level 2 | **85** | 82 |
| cleared level 3 | 0 | 0 |
| lost no life on level 1 | 75 | 73 |
| average score | 26,237 | 25,797 |

- **How it was played:** whole games from a normal start to game over, three lives, sticky actions
  0.25, start delays of 0-30 frames, the likeliest move every time and a new MAME process for each
  game. The final test is seeds 662000-662099; practice is 661000-661099, which chose nothing.
- **Level 2's screens in the final test:** the springboard was reached 85 times and cleared 85,
  losing 11 lives (4 in the water, 5 to birds, 2 in falls). Level 2's jungle was reached 100 times
  and cleared 85, losing 87 lives (86 to snapjaws, 1 in the water); 15 games ended there. Level 2's
  chains were reached 85 times and cleared 85, losing 3 lives (2 to birds, 1 to a snapjaw).
- **After level 2:** level 3's jungle was reached 85 times and cleared 66, losing 89 lives. The
  electric screen was reached 66 times and lost all 168 lives to time, because no net plays it.
- **Level 1:** cleared in 100 of 100 final-test games, losing 29 lives there, 10 in the jungle and
  19 on the chains. Practice gave 99 of 100.
- **A random policy** scored 0 in all 20 games.

## The springboard and the later chains

Both new screens were played by hand-written rules first and then copied by nets.

- **The springboard** (`killscreen.dkongjr_spring_route`, `dkongjr_spring_rules`): the platform,
  the ropes and the birds follow fixed courses read from the game's code. The rules wait for a
  moment from which the platform or a rope carries Junior on, then weigh every way over the vines
  and top floor against the birds and eggs. Its view `jr_springboard` has 119 values, pinned by a
  fixture; most of the vine values are the rules' worth of each move. On direct starts with three
  lives it cleared 200 of 200 on seeds 642000-642199 with 17 lives lost, and the net
  `checkpoints/dkongjr_nets/dkongjr_springboard.pt` cleared 200 of 200 on seeds 647000-647199 with
  24 lives lost (the rules also lost 24 there).
- **The chains from level 2 on** (`dkongjr_later_chains`, `dkongjr_later_view`): level 1's plain way
  rests where the birds' last rows pass, so it clears 0 of 20 tries on level 2's chains. The later
  rules (`later_way`) reckon every way over the next 240 frames backwards against the birds,
  snapjaws and sparks. Their view `jr_later_chains` has 221 values, pinned by a fixture. The rules
  cleared 200 of 200 direct starts on seeds 652000-652199 with 13 lives lost. The net
  `checkpoints/dkongjr_nets/dkongjr_later_chains.pt` cleared 165 of 165 direct starts on seeds
  656000-656164 with 3 lives lost.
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
`jr_jungle` has 96, `jr_chains` 200, `jr_springboard` 119 and `jr_later_chains` 221. Joining them
with `+` gives a Dict of the views and whose turn it is; the later chains come last so they play
level 2's chains while level 1 keeps the old chains net.

- **The jungle view** already holds what the rules think of each move. It takes about 25 ms for
  each state.
- **The springboard view** holds the rules' worth of each move on the vines, and before them
  whether a jump begun now or a little later lands on the platform or a rope.
- **The later chains view** holds the rules' worth of each move over the next 240 frames.
- **Not on the screen:** `junior_wait`, the difficulty setting, the clocks of the platform, ropes
  and moving ladders on the springboard, and the rows the birds will turn into on the chains.
- **Left out of all four:** the game's random number and which way a snapjaw will turn.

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

# the springboard and the chains from level 2 on
uv run python scripts/record_plain.py --screen jr_springboard --seeds 643000-643299 \
  --out data/jr_springboard/plain --random-share 0.2
uv run python scripts/record_plain.py --screen jr_later_chains --seeds 653000-653199 \
  --out data/jr_later/plain --random-share 0.2

# all four as one player
uv run python scripts/join_nets.py --jr checkpoints/dkongjr_nets/jungle.pt \
  checkpoints/dkongjr_nets/chains.pt checkpoints/dkongjr_nets/dkongjr_springboard.pt \
  checkpoints/dkongjr_nets/dkongjr_later_chains.pt --out checkpoints/dkongjr_level2_best.pt
```

The springboard and later-chains nets were trained from those recordings with
`pretrain.py --game dkongjr --jr-screen jr_springboard` and `--jr-screen jr_later_chains`; the
scratch scripts that cached the views and ran them are under `data/tools` (`pt2.py`, `pt_later.py`,
`rec_later.py`), and the recorded games are under `data/jr_springboard` and `data/jr_later`. The
exact holdout and update counts of those two runs were not kept. `eval_policy.py` plays several
games in one MAME process. In this game a seed played after another often gives a different game
than in a process of its own, so whole-game tests use a new MAME process for each game.

## The game

- **What the RAM map covers** (`games/dkongjr.toml`): score, lives, level, screen, bonus, Junior and
  what he holds, and the place of every snapjaw, bird, egg, spark, platform, rope, vine, key and
  fruit. The springboard's platforms and ropes also expose their direction, tick, count and phase.
- **Four screens.** Three end when Junior reaches the key at the top. On the fourth he pushes six
  keys up their chains, and the level goes up. Level 1 has two screens, levels 2 and 3 have three,
  and from level 4 on there are all four.
- **It has a kill screen, by its code.** At level 22 the bonus counter wraps. With that level
  written into memory, the first screen gave too little time; the others were not tried.

## Not done

- No net or rules for the electric screen, so no game clears level 3.
- Level 2's jungle still takes most of the lost lives: 87 of the 100 final-test games lost a life
  there, and 15 ended there.
- No screen from level 4 on was played with these nets, and none of the training was on a level
  above 2.
- Each kept net is from one training run. No reinforcement learning and no text view, and the
  reward weights are untested.
- `killscreen.dkongjr_jungle_planner` tries moves out in MAME (`plan_games.py --game dkongjr`). The
  nets did not copy it.
