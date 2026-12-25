# Centipede (environment only)

`games/centiped.toml` plays Centipede in `KillscreenEnv` with `pixels` and `pixels+ram`. No
agent has been trained on it. A random policy scores 3,239 ± 295 over 20 games and clears the
first wave in 4 of them.

- **It is played with the trackball.** An action turns the ball a fixed number of counts
  before every frame. Four counts move the shooter 2 pixels a frame.
- **What the RAM map covers:** score, lives, the shooter and its shot, the 12 centipede pieces,
  the spider, the flea or scorpion, and all 870 tiles that can hold a mushroom.
- **The game has real luck.** Its random numbers come from the sound chip, so the moment the
  player moves changes what comes next.
- **There is no kill screen in the program.** The centipede gets shorter as the waves go on and
  starts again at 12 pieces. This was read in the program; the furthest a game got was wave 17.
- **Not done:** no Centipede view for `obs_mode`, no planner, no text view, and the reward
  weights are untested.
