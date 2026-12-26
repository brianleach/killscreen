# Donkey Kong Jr.

An agent clears level 1, the jungle and the chains, in nearly every game. It is two nets, one for each
screen, and it never clears level 2, whose second screen, the springboard, no net plays.

## Results

The final test was run once, on 100 games it had never played. The mark was set beforehand from 200
practice games: level 1 cleared in at least 95. It cleared 100. Quote the practice games with it, as 100
of 100 is a little lucky: 296 of 300 together.

| | final test | practice | together |
|---|---:|---:|---:|
| games | 100 | 200 | 300 |
| cleared level 1 | 100 | 196 | 296 |
| cleared the jungle | 100 | 199 | 299 |
| cleared the chains, of those that got there | 100 of 100 | 196 of 199 | 296 of 299 |
| lost no life on level 1 | 79 | 146 | 225 |
| cleared level 1 with two or more of the three lives | 96 | 189 | 285 |
| lives lost in the jungle | 10 | 37 | 47 |
| lives lost on the chains | 15 | 32 | 47 |
| average score | 13,127 | 12,741 | 12,870 |

- **How it was played:** whole games from a normal start to game over, three lives, sticky actions 0.25,
  start delays of 0-30 frames, the likeliest move every time and a new MAME process for each game. Final
  test: seeds 600000-600099. Practice: 630000-630199, which chose nothing.
- **What lives were lost to:** in the jungle 44 to snapjaws, 2 in the water and 1 to a fall. On the chains
  21 to snapjaws, 19 to birds and 7 because time ran out.
- **After level 1:** 242 of the 296 games also cleared the first screen of level 2, which is the jungle
  again. All of those ended on the springboard after it, where the agent stands still until the time runs out.
  The other 54 lost their last life in level 2's jungle. The nets were not trained for level 2 and no mark was set for it, so take this only as what
  happened in these games.
- A random policy scored 0 in all 20 games.

## How it learned

Each net copied a set of hand-written rules. No reinforcement learning was used.

- **The jungle's rules** (`killscreen.dkongjr_jungle_rules`) look about 2.7 seconds ahead. They weigh every
  way Junior can go against where each snapjaw may be by then, with odds measured in recorded games.
- **The chains' rules** (`plain_walk` in `killscreen.dkongjr_chains_route`) take the shortest way to push all
  six keys up, and dodge when an enemy will be in the way.
- **Neither uses the game's random number**, and neither tries moves out in MAME.
- **Copying:** the rules played the recorded games, with some random moves mixed in so that the nets also saw
  how to get out of trouble. The jungle net learned from 200 recorded games. The chains net learned from 500, and in 200
  of those an earlier copy made half of the moves. A tenth of the games were held out of training and only chose
  which weights to keep.

**The nets are not better than the rules they copied.** Each was compared with its rules once, on one screen,
200 games each on the same seeds:

| screen | player | cleared | lives lost |
|---|---|---:|---:|
| jungle (seeds 619000-619199) | net | 199 | 35 |
| | rules | 200 | 32 |
| chains (seeds 626000-626199) | net | 199 | 28 |
| | rules | 200 | 28 |

The rules were not played in whole games.

## What the nets see

Each net plays from a list of numbers worked out from the game's memory, not from the screen: `jr_jungle`
has 96 and `jr_chains` 200. `jr_jungle+jr_chains` gives both, and whose turn it is.

- **The jungle view already holds what the rules think of each move**, so that net has little left to work
  out by itself. It also takes as long as the rules, about 25 ms for each state.
- **Not on the screen, jungle:** how long until Junior's next move on a vine can start, the game's difficulty
  setting, and whether a snapjaw going left is a slow or a fast one.
- **Not on the screen, chains:** the heights at which each bird will turn, and the difficulty setting.
- **Left out of both:** the game's random number, and which way a snapjaw will turn.

## Commands

Record the rules' games, train a copy and join the two nets. Examples come from the ROM, so keep them
under `data/`, which git ignores.

```sh
# the jungle
uv run python scripts/record_plain.py --screen jr_jungle --seeds 616000-616199 \
  --out data/jr_jungle/plain --random-share 0.2
uv run python scripts/pretrain.py --game dkongjr --jr-screen jr_jungle \
  --examples data/jr_jungle/plain --holdout $(seq 616180 616199) --updates 8000 --batch 1024 \
  --learning-rate 1e-3 --weight-decay 0.01 --out checkpoints/dkongjr_nets/jungle.pt

# the chains: a first copy, then games in which it makes half of the moves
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
  --learning-rate 1e-3 --weight-decay 0.01 --out checkpoints/dkongjr_nets/chains.pt

# both as one player
uv run python scripts/join_nets.py --jr checkpoints/dkongjr_nets/jungle.pt \
  checkpoints/dkongjr_nets/chains.pt --out checkpoints/dkongjr_level1.pt
uv run python scripts/eval_policy.py --game dkongjr --policy checkpoints/dkongjr_level1.pt \
  --seeds 631000-631009 --sticky-action-prob 0.25 --start-delay-max-frames 30 \
  --max-steps 20000 --workers 2
```

`eval_policy.py` plays several games in one MAME process. In this game a seed played after another often
gives a different game than in a process of its own, so its results are not the test's, seed by seed.

## The game

- **What the RAM map covers** (`games/dkongjr.toml`): score, lives, level, screen, bonus, Junior and what he
  holds, and the place of every snapjaw, bird, egg, spark, platform, rope, vine, key and fruit.
- **Four screens.** Three end when Junior reaches the key at the top. On the fourth he pushes
  six keys up their chains, and the level goes up. Level 1 has two of the screens, levels 2
  and 3 have three, later ones all four.
- **It has a kill screen, by its code.** At level 22 the bonus counter wraps. With that level
  written into memory, the first screen gave too little time; the others were not tried.

## Not done

- No net or rules for the springboard and the electric screen, so no game gets past level 2's second screen.
- No screen from level 3 on was tried with these nets, and none of the training was on a level above 1.
- Each kept net is from one training run. How much another run would differ was not tried.
- No reinforcement learning and no text view, and the reward weights are untested.
- `killscreen.dkongjr_jungle_planner` tries moves out in MAME (`plan_games.py --game dkongjr`). The nets did not
  copy it.
