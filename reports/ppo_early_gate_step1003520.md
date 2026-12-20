# Champion/candidate gate

- candidate: checkpoints/ppo_early/step_1003520.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 23:08:30
- verdict: KEEP champion (candidate worse on mean_highest_level (1.700 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.70 | -0.25 |
| mean_score | 4826.00 | 4209.50 | -616.50 |
| mean_dots_eaten | 375.30 | 337.65 | -37.65 |
| mean_ghosts_eaten | 3.15 | 2.50 | -0.65 |
| mean_levels_cleared | 0.95 | 0.70 | -0.25 |
| mean_return | 150.92 | 126.63 | -24.29 |
| mean_steps | 1423.35 | 1395.45 | -27.90 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
