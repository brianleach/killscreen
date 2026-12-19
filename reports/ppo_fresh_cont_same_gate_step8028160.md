# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_8028160.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 05:25:09
- verdict: KEEP champion (candidate worse on mean_score (5365.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5365.50 | -1253.50 |
| mean_dots_eaten | 226.60 | 216.65 | -9.95 |
| mean_ghosts_eaten | 7.70 | 5.90 | -1.80 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 47.51 | -12.53 |
| mean_steps | 1124.50 | 1058.75 | -65.75 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
