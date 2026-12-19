# Champion/candidate gate

- candidate: checkpoints/ppo_bc_practice/step_1003520.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 14:36:53
- verdict: KEEP champion (candidate worse on mean_highest_level (1.000 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.00 | -0.30 |
| mean_score | 7397.00 | 2302.50 | -5094.50 |
| mean_dots_eaten | 269.40 | 189.75 | -79.65 |
| mean_ghosts_eaten | 8.50 | 1.15 | -7.35 |
| mean_levels_cleared | 0.30 | 0.00 | -0.30 |
| mean_return | 83.12 | 42.27 | -40.85 |
| mean_steps | 1211.40 | 988.20 | -223.20 |
| max_highest_level | 2.00 | 1.00 | -1.00 |
