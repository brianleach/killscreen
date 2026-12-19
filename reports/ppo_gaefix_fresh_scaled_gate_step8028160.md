# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_8028160.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 02:06:50
- verdict: PROMOTE candidate (candidate better on mean_score (6521.000 vs 6081.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6081.50 | 6521.00 | +439.50 |
| mean_dots_eaten | 215.85 | 222.20 | +6.35 |
| mean_ghosts_eaten | 7.10 | 7.40 | +0.30 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 54.67 | 59.06 | +4.39 |
| mean_steps | 1073.70 | 1092.95 | +19.25 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
