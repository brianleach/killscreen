# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_4014080.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 04:07:05
- verdict: KEEP champion (candidate worse on mean_score (6164.000 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 6164.00 | -455.00 |
| mean_dots_eaten | 226.60 | 214.10 | -12.50 |
| mean_ghosts_eaten | 7.70 | 7.05 | -0.65 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 55.49 | -4.55 |
| mean_steps | 1124.50 | 1050.60 | -73.90 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
