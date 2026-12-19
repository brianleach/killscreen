# Champion/candidate gate

- candidate: checkpoints/ppo_near/step_1511424.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 16:36:55
- verdict: KEEP champion (candidate worse on mean_score (2980.500 vs 7397.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.30 | +0.00 |
| mean_score | 7397.00 | 2980.50 | -4416.50 |
| mean_dots_eaten | 269.40 | 259.55 | -9.85 |
| mean_ghosts_eaten | 8.50 | 1.05 | -7.45 |
| mean_levels_cleared | 0.30 | 0.30 | +0.00 |
| mean_return | 83.12 | 82.65 | -0.47 |
| mean_steps | 1211.40 | 1207.65 | -3.75 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
