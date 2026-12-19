# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_14049280.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 07:21:55
- verdict: KEEP champion (candidate worse on mean_score (6601.500 vs 6646.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6646.00 | 6601.50 | -44.50 |
| mean_dots_eaten | 227.30 | 226.65 | -0.65 |
| mean_ghosts_eaten | 7.70 | 7.60 | -0.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 105.77 | 105.19 | -0.57 |
| mean_steps | 999.90 | 1028.40 | +28.50 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
