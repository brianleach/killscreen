# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_4014080.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 00:50:27
- verdict: PROMOTE candidate (candidate better on mean_score (2760.000 vs 2533.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2533.00 | 2760.00 | +227.00 |
| mean_dots_eaten | 181.50 | 190.90 | +9.40 |
| mean_ghosts_eaten | 2.10 | 2.50 | +0.40 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1918.00 | 2145.00 | +227.00 |
| mean_steps | 980.30 | 1029.25 | +48.95 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
