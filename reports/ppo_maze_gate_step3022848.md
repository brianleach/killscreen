# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_3022848.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 13:55:30
- verdict: KEEP champion (candidate worse on mean_highest_level (2.050 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.05 | -0.25 |
| mean_score | 6889.50 | 5712.50 | -1177.00 |
| mean_dots_eaten | 525.25 | 449.65 | -75.60 |
| mean_ghosts_eaten | 4.95 | 3.30 | -1.65 |
| mean_levels_cleared | 1.30 | 1.05 | -0.25 |
| mean_return | 217.28 | 180.31 | -36.98 |
| mean_steps | 2241.90 | 1851.70 | -390.20 |
| max_highest_level | 4.00 | 3.00 | -1.00 |
