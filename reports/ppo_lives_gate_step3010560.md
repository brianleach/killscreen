# Champion/candidate gate

- candidate: checkpoints/ppo_lives/step_3010560.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 21:26:28
- verdict: KEEP champion (candidate worse on mean_highest_level (1.450 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.45 | -0.50 |
| mean_score | 4826.00 | 3599.00 | -1227.00 |
| mean_dots_eaten | 375.30 | 301.00 | -74.30 |
| mean_ghosts_eaten | 3.15 | 1.75 | -1.40 |
| mean_levels_cleared | 0.95 | 0.45 | -0.50 |
| mean_return | 150.92 | 102.44 | -48.48 |
| mean_steps | 1423.35 | 1254.65 | -168.70 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
