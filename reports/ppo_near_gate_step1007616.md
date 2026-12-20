# Champion/candidate gate

- candidate: checkpoints/ppo_near/step_1007616.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 16:27:21
- verdict: KEEP champion (candidate worse on mean_highest_level (1.050 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.05 | -0.25 |
| mean_score | 7397.00 | 2793.00 | -4604.00 |
| mean_dots_eaten | 269.40 | 239.80 | -29.60 |
| mean_ghosts_eaten | 8.50 | 1.10 | -7.40 |
| mean_levels_cleared | 0.30 | 0.05 | -0.25 |
| mean_return | 83.12 | 63.77 | -19.35 |
| mean_steps | 1211.40 | 1140.15 | -71.25 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
