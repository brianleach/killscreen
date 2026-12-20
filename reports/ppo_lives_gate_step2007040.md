# Champion/candidate gate

- candidate: checkpoints/ppo_lives/step_2007040.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 21:08:23
- verdict: KEEP champion (candidate worse on mean_highest_level (1.900 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.90 | -0.05 |
| mean_score | 4826.00 | 4871.50 | +45.50 |
| mean_dots_eaten | 375.30 | 384.65 | +9.35 |
| mean_ghosts_eaten | 3.15 | 3.25 | +0.10 |
| mean_levels_cleared | 0.95 | 0.90 | -0.05 |
| mean_return | 150.92 | 151.27 | +0.35 |
| mean_steps | 1423.35 | 1535.15 | +111.80 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
