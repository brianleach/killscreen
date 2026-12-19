# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_9998336.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 02:44:59
- verdict: KEEP champion (candidate worse on mean_score (6512.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 6512.50 | -106.50 |
| mean_dots_eaten | 226.60 | 223.55 | -3.05 |
| mean_ghosts_eaten | 7.70 | 7.50 | -0.20 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 58.98 | -1.06 |
| mean_steps | 1124.50 | 1122.50 | -2.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
