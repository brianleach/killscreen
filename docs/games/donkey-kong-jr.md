# Donkey Kong Jr.

In live MAME an agent clears level 1 in 99 of 100, level 2 in 82 of 100 and level 3 in 67 of 100
fresh full games (Dec 31, 2026). It is five nets saved as one checkpoint
(`checkpoints/dkongjr_level3_best.pt`), one for each screen it can play: the jungle, the chains,
the springboard, the chains from level 2 on, and the electric screen. All five play from views
made from the game's memory, not from the screen. Games stop when level 3 is cleared, because
level 4's springboard has other platform and rope ends and no net for it yet.

## Results

The final test was run once on 100 games it had never played, seeds 668000-668099. The mark was set
beforehand from 100 fresh practice games on seeds 667000-667099, which cleared level 3 in 65. The
mark was that count less two standard errors, rounded down to a multiple of 5: 55. It cleared level
3 in 67. The earlier four-net player cleared level 2 in 85 of 100 final-test games on seeds
662000-662099 (practice 82 of 100 on 661000-661099). Every game, with its seed and the nets' hashes:
[five nets](../../reports/dkongjr_level3_full_games.json),
[four nets](../../reports/dkongjr_level2_full_games.json).

| | final test | practice |
|---|---:|---:|
| games | 100 | 100 |
| cleared level 1 | 99 | 100 |
| cleared level 2 | 82 | 82 |
| cleared level 3 | **67** | 65 |
| lost no life on level 1 | 77 | 71 |
| average score | 35,356 | 35,502 |

- **How it was played:** whole games from a normal start, three lives, sticky actions 0.25, start
  delays of 0-30 frames, the likeliest move every time and a new MAME process for each game. The
  final test is seeds 668000-668099; practice is 667000-667099, which chose nothing.
- **Screens in the final test:** level 1's jungle was reached 100 times and cleared 100, losing 15
  lives; its chains were reached 100 times and cleared 99, losing 12 lives. Level 2's jungle was
  reached 99 times and cleared 83, losing 85 lives; the springboard was reached 83 times and
  cleared 82, losing 13 lives; level 2's chains were reached 82 times and cleared 82, losing 2
  lives. Level 3's jungle was reached 82 times and cleared 73, losing 52 lives; the electric
  screen was reached 73 times and cleared 68, losing 35 lives; level 3's chains were reached 68
  times and cleared 67, losing 9 lives.
- **Where the lives go:** level 2's jungle took 85 of the 223 lives lost in the final test, in 49
  games, and 16 games ended there; level 3's jungle took 52. The electric screen took 35 lives and ended 5 games.
- **A random policy** scored 0 in all 20 games.

## The springboard, the later chains and the electric screen

These screens were played by hand-written rules first and then copied by nets. The direct starts are in
[`reports/dkongjr_direct_starts.json`](../../reports/dkongjr_direct_starts.json).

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
  656000-656164 with 3 lives lost, a run planned for 200 games and stopped early.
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
`jr_jungle` has 96, `jr_chains` 200, `jr_springboard` 119, `jr_later_chains` 221 and
`jr_electric` 162. Joining them with `+` gives a Dict of the views and whose turn it is; the later
chains and electric view come last so older joined nets keep their turns.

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
- **Left out of all five:** the game's random number and which way a snapjaw will turn.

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

# all five as one player
uv run python scripts/join_nets.py --jr checkpoints/dkongjr_nets/dkongjr_jungle.pt \
  checkpoints/dkongjr_nets/dkongjr_chains.pt checkpoints/dkongjr_nets/dkongjr_springboard.pt \
  checkpoints/dkongjr_nets/dkongjr_later_chains.pt checkpoints/dkongjr_nets/dkongjr_electric.pt \
  --out checkpoints/dkongjr_level3_best.pt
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
  fruit. The springboard's platforms and ropes also expose their direction, tick, count and phase.
- **Four screens.** Three end when Junior reaches the key at the top. On the fourth he pushes six
  keys up their chains, and the level goes up. Level 1 has two screens, levels 2 and 3 have three,
  and from level 4 on there are all four.
- **It has a kill screen, by its code.** At level 22 the bonus counter wraps. With that level
  written into memory, the first screen gave too little time; the others were not tried.

## Not done

- No net or rules for the springboard from level 4 on, where the platforms and ropes have other
  ends. The level 2 springboard rules now return false on other levels so the player stands still
  there instead of crashing; games stop when level 3 is cleared.
- No screen from level 4 on was trained, and none of the training was on a level above 3.
- Level 2's jungle still takes the most lives: 49 of the 100 final-test games lost 85 there, and 16
  ended there. Level 3's jungle took 52 lives and ended 9 games.
- Each kept net is from one training run. No reinforcement learning and no text view, and the
  reward weights are untested.
- `killscreen.dkongjr_jungle_planner` tries moves out in MAME (`plan_games.py --game dkongjr`). The
  nets did not copy it.
