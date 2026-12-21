# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_6008832.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:32:59
- verdict: KEEP champion (candidate worse on mean_highest_level (2.150 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.15 | -0.15 |
| mean_score | 6478.50 | 6157.00 | -321.50 |
| mean_dots_eaten | 530.35 | 489.00 | -41.35 |
| mean_ghosts_eaten | 3.40 | 3.80 | +0.40 |
| mean_levels_cleared | 1.30 | 1.15 | -0.15 |
| mean_return | 217.75 | 198.23 | -19.53 |
| mean_steps | 2304.55 | 1994.00 | -310.55 |
| max_highest_level | 4.00 | 3.00 | -1.00 |
