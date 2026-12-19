# Champion/candidate gate

- candidate: checkpoints/ppo_bc_practice/step_4014080.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 15:28:22
- verdict: KEEP champion (candidate worse on mean_highest_level (1.000 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.00 | -0.30 |
| mean_score | 7397.00 | 2708.50 | -4688.50 |
| mean_dots_eaten | 269.40 | 232.35 | -37.05 |
| mean_ghosts_eaten | 8.50 | 1.05 | -7.45 |
| mean_levels_cleared | 0.30 | 0.00 | -0.30 |
| mean_return | 83.12 | 55.02 | -28.10 |
| mean_steps | 1211.40 | 1090.85 | -120.55 |
| max_highest_level | 2.00 | 1.00 | -1.00 |
