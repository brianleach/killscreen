# Champion/candidate gate

- candidate: checkpoints/ppo_bc_practice/step_2007040.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 14:53:56
- verdict: KEEP champion (candidate worse on mean_highest_level (1.000 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.00 | -0.30 |
| mean_score | 7397.00 | 2905.00 | -4492.00 |
| mean_dots_eaten | 269.40 | 221.00 | -48.40 |
| mean_ghosts_eaten | 8.50 | 1.80 | -6.70 |
| mean_levels_cleared | 0.30 | 0.00 | -0.30 |
| mean_return | 83.12 | 51.84 | -31.28 |
| mean_steps | 1211.40 | 1053.30 | -158.10 |
| max_highest_level | 2.00 | 1.00 | -1.00 |
