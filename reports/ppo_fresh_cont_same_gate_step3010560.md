# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_3010560.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 03:47:11
- verdict: KEEP champion (candidate worse on mean_score (5063.000 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5063.00 | -1556.00 |
| mean_dots_eaten | 226.60 | 204.30 | -22.30 |
| mean_ghosts_eaten | 7.70 | 5.75 | -1.95 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 44.48 | -15.56 |
| mean_steps | 1124.50 | 1015.50 | -109.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
