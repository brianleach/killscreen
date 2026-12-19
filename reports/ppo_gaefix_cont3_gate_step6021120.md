# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_6021120.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 01:29:43
- verdict: PROMOTE candidate (candidate better on mean_score (2829.000 vs 2760.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2760.00 | 2829.00 | +69.00 |
| mean_dots_eaten | 190.90 | 190.40 | -0.50 |
| mean_ghosts_eaten | 2.50 | 2.60 | +0.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 2145.00 | 2214.00 | +69.00 |
| mean_steps | 1029.25 | 980.00 | -49.25 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
