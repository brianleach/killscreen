# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_5017600.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 01:10:04
- verdict: KEEP champion (candidate worse on mean_score (2712.000 vs 2760.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2760.00 | 2712.00 | -48.00 |
| mean_dots_eaten | 190.90 | 188.70 | -2.20 |
| mean_ghosts_eaten | 2.50 | 2.45 | -0.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 2145.00 | 2097.00 | -48.00 |
| mean_steps | 1029.25 | 1014.60 | -14.65 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
