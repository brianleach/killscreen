# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_6021120.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 04:46:09
- verdict: KEEP champion (candidate worse on mean_score (5527.000 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5527.00 | -1092.00 |
| mean_dots_eaten | 226.60 | 211.60 | -15.00 |
| mean_ghosts_eaten | 7.70 | 6.25 | -1.45 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 49.12 | -10.92 |
| mean_steps | 1124.50 | 1071.25 | -53.25 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
