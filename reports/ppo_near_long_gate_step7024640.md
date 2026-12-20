# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_7024640.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 19:33:16
- verdict: PROMOTE candidate (candidate better on mean_score (4253.000 vs 3931.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.90 | 1.90 | +0.00 |
| mean_score | 3931.50 | 4253.00 | +321.50 |
| mean_dots_eaten | 333.85 | 347.80 | +13.95 |
| mean_ghosts_eaten | 1.65 | 2.30 | +0.65 |
| mean_levels_cleared | 0.90 | 0.90 | +0.00 |
| mean_return | 135.90 | 140.00 | +4.10 |
| mean_steps | 1371.90 | 1361.15 | -10.75 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
