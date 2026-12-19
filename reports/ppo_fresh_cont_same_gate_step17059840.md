# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_17059840.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:21:11
- verdict: PROMOTE candidate (candidate better on mean_score (6950.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 6950.50 | +331.50 |
| mean_dots_eaten | 226.60 | 229.55 | +2.95 |
| mean_ghosts_eaten | 7.70 | 8.00 | +0.30 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 63.35 | +3.31 |
| mean_steps | 1124.50 | 1082.65 | -41.85 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
