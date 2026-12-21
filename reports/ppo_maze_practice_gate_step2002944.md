# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_2002944.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:02:40
- verdict: KEEP champion (candidate worse on mean_highest_level (2.250 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.25 | -0.05 |
| mean_score | 6478.50 | 6448.50 | -30.00 |
| mean_dots_eaten | 530.35 | 511.15 | -19.20 |
| mean_ghosts_eaten | 3.40 | 3.90 | +0.50 |
| mean_levels_cleared | 1.30 | 1.25 | -0.05 |
| mean_return | 217.75 | 210.53 | -7.22 |
| mean_steps | 2304.55 | 2207.05 | -97.50 |
| max_highest_level | 4.00 | 4.00 | +0.00 |
