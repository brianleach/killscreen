# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_4014080.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 18:38:39
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.900 vs 1.700))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.70 | 1.90 | +0.20 |
| mean_score | 3498.00 | 3931.50 | +433.50 |
| mean_dots_eaten | 301.90 | 333.85 | +31.95 |
| mean_ghosts_eaten | 1.35 | 1.65 | +0.30 |
| mean_levels_cleared | 0.70 | 0.90 | +0.20 |
| mean_return | 116.16 | 135.90 | +19.75 |
| mean_steps | 1307.15 | 1371.90 | +64.75 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
