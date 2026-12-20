# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_1003520.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 17:44:05
- verdict: PROMOTE candidate (candidate better on mean_score (3307.500 vs 3288.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.55 | 1.55 | +0.00 |
| mean_score | 3288.50 | 3307.50 | +19.00 |
| mean_dots_eaten | 286.95 | 284.85 | -2.10 |
| mean_ghosts_eaten | 1.15 | 1.30 | +0.15 |
| mean_levels_cleared | 0.55 | 0.55 | +0.00 |
| mean_return | 103.54 | 103.43 | -0.11 |
| mean_steps | 1273.30 | 1256.55 | -16.75 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
