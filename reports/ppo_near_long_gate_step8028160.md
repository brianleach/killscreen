# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_8028160.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 19:51:24
- verdict: KEEP champion (candidate worse on mean_highest_level (1.850 vs 1.900))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.90 | 1.85 | -0.05 |
| mean_score | 4253.00 | 4426.00 | +173.00 |
| mean_dots_eaten | 347.80 | 364.10 | +16.30 |
| mean_ghosts_eaten | 2.30 | 2.35 | +0.05 |
| mean_levels_cleared | 0.90 | 0.85 | -0.05 |
| mean_return | 140.00 | 142.55 | +2.55 |
| mean_steps | 1361.15 | 1420.30 | +59.15 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
