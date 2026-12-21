# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_5007360.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:26:58
- verdict: KEEP champion (candidate worse on mean_highest_level (2.150 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.15 | -0.15 |
| mean_score | 6478.50 | 6356.50 | -122.00 |
| mean_dots_eaten | 530.35 | 486.75 | -43.60 |
| mean_ghosts_eaten | 3.40 | 4.30 | +0.90 |
| mean_levels_cleared | 1.30 | 1.15 | -0.15 |
| mean_return | 217.75 | 196.87 | -20.88 |
| mean_steps | 2304.55 | 1974.05 | -330.50 |
| max_highest_level | 4.00 | 3.00 | -1.00 |
