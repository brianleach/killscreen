# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_9996288.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:55:08
- verdict: KEEP champion (candidate worse on mean_score (6741.000 vs 6786.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.45 | 2.45 | +0.00 |
| mean_score | 6786.50 | 6741.00 | -45.50 |
| mean_dots_eaten | 555.15 | 555.40 | +0.25 |
| mean_ghosts_eaten | 3.75 | 3.35 | -0.40 |
| mean_levels_cleared | 1.45 | 1.45 | +0.00 |
| mean_return | 233.64 | 233.57 | -0.07 |
| mean_steps | 2302.45 | 2259.95 | -42.50 |
| max_highest_level | 4.00 | 4.00 | +0.00 |
