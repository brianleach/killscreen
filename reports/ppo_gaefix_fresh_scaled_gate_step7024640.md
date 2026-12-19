# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_7024640.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 01:47:21
- verdict: PROMOTE candidate (candidate better on mean_score (6081.500 vs 5474.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 5474.00 | 6081.50 | +607.50 |
| mean_dots_eaten | 200.50 | 215.85 | +15.35 |
| mean_ghosts_eaten | 6.60 | 7.10 | +0.50 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 48.59 | 54.67 | +6.08 |
| mean_steps | 1053.30 | 1073.70 | +20.40 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
