# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_9031680.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 02:26:23
- verdict: PROMOTE candidate (candidate better on mean_score (6619.000 vs 6521.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6521.00 | 6619.00 | +98.00 |
| mean_dots_eaten | 222.20 | 226.60 | +4.40 |
| mean_ghosts_eaten | 7.40 | 7.70 | +0.30 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 59.06 | 60.04 | +0.98 |
| mean_steps | 1092.95 | 1124.50 | +31.55 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
