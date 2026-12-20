# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_0503808.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 13:39:11
- verdict: KEEP champion (candidate worse on mean_highest_level (2.250 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.25 | -0.05 |
| mean_score | 6478.50 | 6166.00 | -312.50 |
| mean_dots_eaten | 530.35 | 505.50 | -24.85 |
| mean_ghosts_eaten | 3.40 | 3.25 | -0.15 |
| mean_levels_cleared | 1.30 | 1.25 | -0.05 |
| mean_return | 217.75 | 207.71 | -10.04 |
| mean_steps | 2304.55 | 2151.95 | -152.60 |
| max_highest_level | 4.00 | 3.00 | -1.00 |
