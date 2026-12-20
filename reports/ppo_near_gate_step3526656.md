# Champion/candidate gate

- candidate: checkpoints/ppo_near/step_3526656.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 17:15:38
- verdict: KEEP champion (candidate worse on mean_highest_level (1.450 vs 1.550))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.55 | 1.45 | -0.10 |
| mean_score | 3288.50 | 3178.00 | -110.50 |
| mean_dots_eaten | 286.95 | 275.90 | -11.05 |
| mean_ghosts_eaten | 1.15 | 1.15 | +0.00 |
| mean_levels_cleared | 0.55 | 0.45 | -0.10 |
| mean_return | 103.54 | 95.24 | -8.29 |
| mean_steps | 1273.30 | 1206.70 | -66.60 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
