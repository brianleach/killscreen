# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_9031680.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 02:53:06
- verdict: PROMOTE candidate (candidate better on mean_score (6619.000 vs 2829.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2829.00 | 6619.00 | +3790.00 |
| mean_dots_eaten | 190.40 | 226.60 | +36.20 |
| mean_ghosts_eaten | 2.60 | 7.70 | +5.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 2214.00 | 60.04 | -2153.96 |
| mean_steps | 980.00 | 1124.50 | +144.50 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
