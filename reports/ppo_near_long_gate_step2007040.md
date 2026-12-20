# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_2007040.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 18:02:18
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.650 vs 1.550))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.55 | 1.65 | +0.10 |
| mean_score | 3307.50 | 3477.50 | +170.00 |
| mean_dots_eaten | 284.85 | 297.45 | +12.60 |
| mean_ghosts_eaten | 1.30 | 1.45 | +0.15 |
| mean_levels_cleared | 0.55 | 0.65 | +0.10 |
| mean_return | 103.43 | 112.13 | +8.70 |
| mean_steps | 1256.55 | 1308.40 | +51.85 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
