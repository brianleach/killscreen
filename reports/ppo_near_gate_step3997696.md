# Champion/candidate gate

- candidate: checkpoints/ppo_near/step_3997696.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 17:24:44
- verdict: KEEP champion (candidate worse on mean_highest_level (1.500 vs 1.550))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.55 | 1.50 | -0.05 |
| mean_score | 3288.50 | 3165.00 | -123.50 |
| mean_dots_eaten | 286.95 | 276.00 | -10.95 |
| mean_ghosts_eaten | 1.15 | 1.10 | -0.05 |
| mean_levels_cleared | 0.55 | 0.50 | -0.05 |
| mean_return | 103.54 | 97.47 | -6.07 |
| mean_steps | 1273.30 | 1197.15 | -76.15 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
