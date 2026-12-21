# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_3004416.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:11:16
- verdict: KEEP champion (candidate worse on mean_highest_level (2.250 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.25 | -0.05 |
| mean_score | 6478.50 | 6388.00 | -90.50 |
| mean_dots_eaten | 530.35 | 505.10 | -25.25 |
| mean_ghosts_eaten | 3.40 | 4.15 | +0.75 |
| mean_levels_cleared | 1.30 | 1.25 | -0.05 |
| mean_return | 217.75 | 207.84 | -9.92 |
| mean_steps | 2304.55 | 2093.30 | -211.25 |
| max_highest_level | 4.00 | 4.00 | +0.00 |
