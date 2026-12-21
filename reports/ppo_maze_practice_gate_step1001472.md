# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_1001472.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 09:53:56
- verdict: KEEP champion (candidate worse on mean_highest_level (2.250 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.25 | -0.05 |
| mean_score | 6478.50 | 6563.00 | +84.50 |
| mean_dots_eaten | 530.35 | 518.30 | -12.05 |
| mean_ghosts_eaten | 3.40 | 4.25 | +0.85 |
| mean_levels_cleared | 1.30 | 1.25 | -0.05 |
| mean_return | 217.75 | 211.59 | -6.16 |
| mean_steps | 2304.55 | 2152.60 | -151.95 |
| max_highest_level | 4.00 | 5.00 | +1.00 |
