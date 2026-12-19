# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_9031680.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 05:44:15
- verdict: PROMOTE candidate (candidate better on mean_score (6287.500 vs 6247.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6247.50 | 6287.50 | +40.00 |
| mean_dots_eaten | 220.85 | 227.45 | +6.60 |
| mean_ghosts_eaten | 7.20 | 7.05 | -0.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 100.49 | 102.21 | +1.72 |
| mean_steps | 994.75 | 1026.95 | +32.20 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
