# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_4030464.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 14:02:06
- verdict: KEEP champion (candidate worse on mean_highest_level (2.250 vs 2.400))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.40 | 2.25 | -0.15 |
| mean_score | 6813.00 | 6223.00 | -590.00 |
| mean_dots_eaten | 544.20 | 503.40 | -40.80 |
| mean_ghosts_eaten | 3.70 | 3.30 | -0.40 |
| mean_levels_cleared | 1.40 | 1.25 | -0.15 |
| mean_return | 228.25 | 207.05 | -21.20 |
| mean_steps | 2263.90 | 1990.05 | -273.85 |
| max_highest_level | 3.00 | 5.00 | +2.00 |
