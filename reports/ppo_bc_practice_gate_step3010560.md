# Champion/candidate gate

- candidate: checkpoints/ppo_bc_practice/step_3010560.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 15:11:03
- verdict: KEEP champion (candidate worse on mean_highest_level (1.000 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.00 | -0.30 |
| mean_score | 7397.00 | 2669.00 | -4728.00 |
| mean_dots_eaten | 269.40 | 228.40 | -41.00 |
| mean_ghosts_eaten | 8.50 | 1.05 | -7.45 |
| mean_levels_cleared | 0.30 | 0.00 | -0.30 |
| mean_return | 83.12 | 53.83 | -29.29 |
| mean_steps | 1211.40 | 1084.10 | -127.30 |
| max_highest_level | 2.00 | 1.00 | -1.00 |
