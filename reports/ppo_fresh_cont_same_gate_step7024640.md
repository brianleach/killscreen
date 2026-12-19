# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_7024640.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 05:05:56
- verdict: KEEP champion (candidate worse on mean_score (5295.000 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5295.00 | -1324.00 |
| mean_dots_eaten | 226.60 | 216.80 | -9.80 |
| mean_ghosts_eaten | 7.70 | 5.55 | -2.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 46.80 | -13.24 |
| mean_steps | 1124.50 | 1029.40 | -95.10 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
