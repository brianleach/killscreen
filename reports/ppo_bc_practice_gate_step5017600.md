# Champion/candidate gate

- candidate: checkpoints/ppo_bc_practice/step_5017600.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 15:45:31
- verdict: KEEP champion (candidate worse on mean_highest_level (1.050 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.05 | -0.25 |
| mean_score | 7397.00 | 2774.00 | -4623.00 |
| mean_dots_eaten | 269.40 | 238.90 | -30.50 |
| mean_ghosts_eaten | 8.50 | 1.05 | -7.45 |
| mean_levels_cleared | 0.30 | 0.05 | -0.25 |
| mean_return | 83.12 | 59.48 | -23.64 |
| mean_steps | 1211.40 | 1199.85 | -11.55 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
