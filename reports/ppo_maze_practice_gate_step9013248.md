# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_9013248.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:49:20
- verdict: KEEP champion (candidate worse on mean_highest_level (2.300 vs 2.450))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.45 | 2.30 | -0.15 |
| mean_score | 6786.50 | 6409.50 | -377.00 |
| mean_dots_eaten | 555.15 | 525.05 | -30.10 |
| mean_ghosts_eaten | 3.75 | 3.45 | -0.30 |
| mean_levels_cleared | 1.45 | 1.30 | -0.15 |
| mean_return | 233.64 | 216.79 | -16.85 |
| mean_steps | 2302.45 | 2145.30 | -157.15 |
| max_highest_level | 4.00 | 4.00 | +0.00 |
