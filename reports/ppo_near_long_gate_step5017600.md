# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_5017600.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 18:56:49
- verdict: KEEP champion (candidate worse on mean_highest_level (1.800 vs 1.900))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.90 | 1.80 | -0.10 |
| mean_score | 3931.50 | 3922.00 | -9.50 |
| mean_dots_eaten | 333.85 | 328.90 | -4.95 |
| mean_ghosts_eaten | 1.65 | 1.70 | +0.05 |
| mean_levels_cleared | 0.90 | 0.80 | -0.10 |
| mean_return | 135.90 | 129.38 | -6.52 |
| mean_steps | 1371.90 | 1384.10 | +12.20 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
