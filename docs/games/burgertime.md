# BurgerTime (environment only)

`games/btime.toml` plays BurgerTime in `KillscreenEnv` with `pixels` and `pixels+ram`. No agent
has been trained on it. A random policy scores 98 ± 35 over 20 games and never clears a level.

- **What the RAM map covers:** score, lives, level, pepper, the kind, place and fall of every
  burger piece, six enemy slots with kind, place, stun time and direction, the bonus food, and
  the floors and ladders of the level.
- **The game has no luck.** The same moves meet the same enemies. Sticky actions and the start
  delay provide the variety.
- **There is no hard kill screen.** Six layouts repeat, and level 28 is where the enemies reach
  full speed. After level 255 the counter goes back to 0. These levels were reached by writing
  to memory, not by playing.
- **Not done:** no BurgerTime view for `obs_mode`, no planner, no text view, and the reward
  weights are untested. Which parts of a piece were already walked on shows only in the pixels.
