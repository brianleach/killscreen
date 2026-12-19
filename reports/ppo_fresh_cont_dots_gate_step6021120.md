# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_6021120.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 04:45:36
- verdict: KEEP champion (candidate worse on mean_score (6134.500 vs 6143.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6143.50 | 6134.50 | -9.00 |
| mean_dots_eaten | 221.05 | 218.95 | -2.10 |
| mean_ghosts_eaten | 7.05 | 7.00 | -0.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 99.49 | 98.98 | -0.51 |
| mean_steps | 1016.00 | 953.00 | -63.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
