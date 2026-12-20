# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_3010560.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 18:20:30
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.700 vs 1.650))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.65 | 1.70 | +0.05 |
| mean_score | 3477.50 | 3498.00 | +20.50 |
| mean_dots_eaten | 297.45 | 301.90 | +4.45 |
| mean_ghosts_eaten | 1.45 | 1.35 | -0.10 |
| mean_levels_cleared | 0.65 | 0.70 | +0.05 |
| mean_return | 112.13 | 116.16 | +4.03 |
| mean_steps | 1308.40 | 1307.15 | -1.25 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
