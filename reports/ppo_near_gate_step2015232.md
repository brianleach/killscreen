# Champion/candidate gate

- candidate: checkpoints/ppo_near/step_2015232.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 16:46:27
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.400 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.40 | +0.10 |
| mean_score | 7397.00 | 2981.50 | -4415.50 |
| mean_dots_eaten | 269.40 | 260.65 | -8.75 |
| mean_ghosts_eaten | 8.50 | 1.00 | -7.50 |
| mean_levels_cleared | 0.30 | 0.40 | +0.10 |
| mean_return | 83.12 | 87.99 | +4.87 |
| mean_steps | 1211.40 | 1229.85 | +18.45 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
