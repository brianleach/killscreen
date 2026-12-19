# Champion/candidate gate

- candidate: checkpoints/ppo_clear/step_1511424.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 10:47:12
- verdict: KEEP champion (candidate worse on mean_highest_level (1.000 vs 1.150))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.15 | 1.00 | -0.15 |
| mean_score | 6811.50 | 5538.00 | -1273.50 |
| mean_dots_eaten | 245.25 | 227.30 | -17.95 |
| mean_ghosts_eaten | 7.75 | 5.95 | -1.80 |
| mean_levels_cleared | 0.15 | 0.00 | -0.15 |
| mean_return | 68.40 | 54.97 | -13.43 |
| mean_steps | 1107.70 | 1067.15 | -40.55 |
| max_highest_level | 2.00 | 1.00 | -1.00 |
