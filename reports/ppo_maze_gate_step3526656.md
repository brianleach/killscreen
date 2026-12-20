# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_3526656.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 13:58:51
- verdict: PROMOTE candidate (candidate better on mean_highest_level (2.400 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.40 | +0.10 |
| mean_score | 6889.50 | 6813.00 | -76.50 |
| mean_dots_eaten | 525.25 | 544.20 | +18.95 |
| mean_ghosts_eaten | 4.95 | 3.70 | -1.25 |
| mean_levels_cleared | 1.30 | 1.40 | +0.10 |
| mean_return | 217.28 | 228.25 | +10.97 |
| mean_steps | 2241.90 | 2263.90 | +22.00 |
| max_highest_level | 4.00 | 3.00 | -1.00 |
