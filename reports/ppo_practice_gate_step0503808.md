# Champion/candidate gate

- candidate: checkpoints/ppo_practice/step_0503808.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 13:33:37
- verdict: KEEP champion (candidate worse on mean_highest_level (1.150 vs 1.200))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.20 | 1.15 | -0.05 |
| mean_score | 7264.50 | 7152.00 | -112.50 |
| mean_dots_eaten | 257.15 | 249.50 | -7.65 |
| mean_ghosts_eaten | 8.40 | 8.15 | -0.25 |
| mean_levels_cleared | 0.20 | 0.15 | -0.05 |
| mean_return | 74.66 | 69.79 | -4.87 |
| mean_steps | 1136.85 | 1113.10 | -23.75 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
