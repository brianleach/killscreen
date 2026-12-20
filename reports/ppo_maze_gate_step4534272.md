# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_4534272.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 14:05:23
- verdict: KEEP champion (candidate worse on mean_highest_level (2.300 vs 2.400))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.40 | 2.30 | -0.10 |
| mean_score | 6813.00 | 6771.50 | -41.50 |
| mean_dots_eaten | 544.20 | 534.85 | -9.35 |
| mean_ghosts_eaten | 3.70 | 4.35 | +0.65 |
| mean_levels_cleared | 1.40 | 1.30 | -0.10 |
| mean_return | 228.25 | 220.23 | -8.02 |
| mean_steps | 2263.90 | 2207.35 | -56.55 |
| max_highest_level | 3.00 | 4.00 | +1.00 |
