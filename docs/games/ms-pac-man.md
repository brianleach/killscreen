# Ms. Pac-Man (environment only)

`games/mspacman.toml` plays Ms. Pac-Man in `KillscreenEnv` with every Pac-Man view: `pixels`,
`pixels+ram`, `maze` and `text`. No agent has been trained on it. A random policy scores
653 ± 52 over 20 games and never clears a level.

- **An earlier Pac-Man agent already plays it.** `maze3.pt`, which never saw this game, scores
  6,504 ± 428 over 20 games (seeds 63000-63019), clears level 1 in all of them and level 2 in
  10. One game reached level 5.
- **Four mazes.** The maze view follows the game from one to the next.
- **The ghosts are less predictable than Pac-Man's.** Two of them wander at random at the start
  of each life, and one frame of delay changes their paths.
- **It has a kill screen of sorts.** In MAME the machine restarts itself some time after level
  133. This was reached by writing to memory, not by playing. The episode ends there, with the
  score and level of the step before.
- **Not done:** the maze view does not show the fruit, and the reward weights are Pac-Man's,
  untested here.
