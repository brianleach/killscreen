# Champion/candidate gate

- candidate: checkpoints/ppo_bc_practice/step_6021120.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 16:02:40
- verdict: KEEP champion (candidate worse on mean_highest_level (1.000 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.00 | -0.30 |
| mean_score | 7397.00 | 2729.50 | -4667.50 |
| mean_dots_eaten | 269.40 | 235.45 | -33.95 |
| mean_ghosts_eaten | 8.50 | 1.00 | -7.50 |
| mean_levels_cleared | 0.30 | 0.00 | -0.30 |
| mean_return | 83.12 | 55.93 | -27.19 |
| mean_steps | 1211.40 | 1176.90 | -34.50 |
| max_highest_level | 2.00 | 1.00 | -1.00 |
