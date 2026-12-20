# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_9031680.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 20:09:32
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.950 vs 1.900))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.90 | 1.95 | +0.05 |
| mean_score | 4253.00 | 4826.00 | +573.00 |
| mean_dots_eaten | 347.80 | 375.30 | +27.50 |
| mean_ghosts_eaten | 2.30 | 3.15 | +0.85 |
| mean_levels_cleared | 0.90 | 0.95 | +0.05 |
| mean_return | 140.00 | 150.92 | +10.92 |
| mean_steps | 1361.15 | 1423.35 | +62.20 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
