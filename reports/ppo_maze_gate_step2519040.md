# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_2519040.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 13:52:17
- verdict: PROMOTE candidate (candidate better on mean_score (6889.500 vs 6511.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.30 | +0.00 |
| mean_score | 6511.00 | 6889.50 | +378.50 |
| mean_dots_eaten | 517.60 | 525.25 | +7.65 |
| mean_ghosts_eaten | 3.85 | 4.95 | +1.10 |
| mean_levels_cleared | 1.30 | 1.30 | +0.00 |
| mean_return | 214.70 | 217.28 | +2.58 |
| mean_steps | 2160.65 | 2241.90 | +81.25 |
| max_highest_level | 5.00 | 4.00 | -1.00 |
