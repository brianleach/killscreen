# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_18063360.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:39:29
- verdict: PROMOTE candidate (candidate better on mean_score (6777.000 vs 6646.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6646.00 | 6777.00 | +131.00 |
| mean_dots_eaten | 227.30 | 230.20 | +2.90 |
| mean_ghosts_eaten | 7.70 | 7.85 | +0.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 105.77 | 107.66 | +1.89 |
| mean_steps | 999.90 | 1016.80 | +16.90 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
