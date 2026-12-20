# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_4995072.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 14:08:24
- verdict: KEEP champion (candidate worse on mean_highest_level (2.000 vs 2.400))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.40 | 2.00 | -0.40 |
| mean_score | 6813.00 | 5600.50 | -1212.50 |
| mean_dots_eaten | 544.20 | 447.15 | -97.05 |
| mean_ghosts_eaten | 3.70 | 3.15 | -0.55 |
| mean_levels_cleared | 1.40 | 1.00 | -0.40 |
| mean_return | 228.25 | 177.63 | -50.63 |
| mean_steps | 2263.90 | 1815.15 | -448.75 |
| max_highest_level | 3.00 | 3.00 | +0.00 |
