# Champion/candidate gate

- candidate: checkpoints/ppo_practice/step_1511424.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 13:51:27
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.300 vs 1.200))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.20 | 1.30 | +0.10 |
| mean_score | 7264.50 | 7397.00 | +132.50 |
| mean_dots_eaten | 257.15 | 269.40 | +12.25 |
| mean_ghosts_eaten | 8.40 | 8.50 | +0.10 |
| mean_levels_cleared | 0.20 | 0.30 | +0.10 |
| mean_return | 74.66 | 83.12 | +8.46 |
| mean_steps | 1136.85 | 1211.40 | +74.55 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
