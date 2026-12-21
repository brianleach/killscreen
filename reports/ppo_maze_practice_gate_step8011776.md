# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_8011776.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:43:50
- verdict: KEEP champion (candidate worse on mean_highest_level (2.200 vs 2.450))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.45 | 2.20 | -0.25 |
| mean_score | 6786.50 | 6231.50 | -555.00 |
| mean_dots_eaten | 555.15 | 494.55 | -60.60 |
| mean_ghosts_eaten | 3.75 | 3.70 | -0.05 |
| mean_levels_cleared | 1.45 | 1.20 | -0.25 |
| mean_return | 233.64 | 201.87 | -31.77 |
| mean_steps | 2302.45 | 2015.75 | -286.70 |
| max_highest_level | 4.00 | 3.00 | -1.00 |
