# Donkey Kong Jr. (environment only)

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
