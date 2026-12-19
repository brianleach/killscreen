# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_16056320.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:00:44
- verdict: KEEP champion (candidate worse on mean_score (6518.000 vs 6646.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6646.00 | 6518.00 | -128.00 |
| mean_dots_eaten | 227.30 | 225.30 | -2.00 |
| mean_ghosts_eaten | 7.70 | 7.65 | -0.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 105.77 | 104.09 | -1.68 |
| mean_steps | 999.90 | 1029.65 | +29.75 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
