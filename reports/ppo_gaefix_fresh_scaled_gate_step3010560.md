# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_3010560.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 00:29:44
- verdict: PROMOTE candidate (candidate better on mean_score (3719.000 vs 3113.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 3113.00 | 3719.00 | +606.00 |
| mean_dots_eaten | 186.80 | 193.40 | +6.60 |
| mean_ghosts_eaten | 4.00 | 5.05 | +1.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 24.98 | 31.04 | +6.06 |
| mean_steps | 995.80 | 1016.75 | +20.95 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
