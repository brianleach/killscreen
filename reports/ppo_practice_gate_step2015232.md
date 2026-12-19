# Champion/candidate gate

- candidate: checkpoints/ppo_practice/step_2015232.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 14:00:23
- verdict: KEEP champion (candidate worse on mean_highest_level (1.250 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.25 | -0.05 |
| mean_score | 7397.00 | 7229.50 | -167.50 |
| mean_dots_eaten | 269.40 | 263.25 | -6.15 |
| mean_ghosts_eaten | 8.50 | 8.45 | -0.05 |
| mean_levels_cleared | 0.30 | 0.25 | -0.05 |
| mean_return | 83.12 | 79.01 | -4.11 |
| mean_steps | 1211.40 | 1191.35 | -20.05 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
