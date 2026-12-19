# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_14049280.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 07:22:52
- verdict: KEEP champion (candidate worse on mean_score (5854.000 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5854.00 | -765.00 |
| mean_dots_eaten | 226.60 | 222.30 | -4.30 |
| mean_ghosts_eaten | 7.70 | 6.55 | -1.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 52.39 | -7.65 |
| mean_steps | 1124.50 | 1044.50 | -80.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
