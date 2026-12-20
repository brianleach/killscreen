# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_2015232.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 13:49:01
- verdict: KEEP champion (candidate worse on mean_highest_level (2.100 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.10 | -0.20 |
| mean_score | 6511.00 | 5917.50 | -593.50 |
| mean_dots_eaten | 517.60 | 463.55 | -54.05 |
| mean_ghosts_eaten | 3.85 | 3.70 | -0.15 |
| mean_levels_cleared | 1.30 | 1.10 | -0.20 |
| mean_return | 214.70 | 186.88 | -27.83 |
| mean_steps | 2160.65 | 1887.35 | -273.30 |
| max_highest_level | 5.00 | 5.00 | +0.00 |
