# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_4014080.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 00:48:26
- verdict: PROMOTE candidate (candidate better on mean_score (5474.000 vs 3719.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 3719.00 | 5474.00 | +1755.00 |
| mean_dots_eaten | 193.40 | 200.50 | +7.10 |
| mean_ghosts_eaten | 5.05 | 6.60 | +1.55 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 31.04 | 48.59 | +17.55 |
| mean_steps | 1016.75 | 1053.30 | +36.55 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
