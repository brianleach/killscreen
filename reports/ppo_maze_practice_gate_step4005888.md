# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_4005888.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:19:45
- verdict: KEEP champion (candidate worse on mean_highest_level (2.200 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.20 | -0.10 |
| mean_score | 6478.50 | 6257.00 | -221.50 |
| mean_dots_eaten | 530.35 | 503.50 | -26.85 |
| mean_ghosts_eaten | 3.40 | 3.45 | +0.05 |
| mean_levels_cleared | 1.30 | 1.20 | -0.10 |
| mean_return | 217.75 | 205.31 | -12.44 |
| mean_steps | 2304.55 | 2094.95 | -209.60 |
| max_highest_level | 4.00 | 4.00 | +0.00 |
