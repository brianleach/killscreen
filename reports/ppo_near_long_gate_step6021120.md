# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_6021120.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 19:15:09
- verdict: KEEP champion (candidate worse on mean_highest_level (1.850 vs 1.900))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.90 | 1.85 | -0.05 |
| mean_score | 3931.50 | 4122.00 | +190.50 |
| mean_dots_eaten | 333.85 | 341.90 | +8.05 |
| mean_ghosts_eaten | 1.65 | 2.00 | +0.35 |
| mean_levels_cleared | 0.90 | 0.85 | -0.05 |
| mean_return | 135.90 | 135.33 | -0.57 |
| mean_steps | 1371.90 | 1364.75 | -7.15 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
