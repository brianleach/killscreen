# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_19066880.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:59:53
- verdict: PROMOTE candidate (candidate better on mean_score (7069.500 vs 6950.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6950.50 | 7069.50 | +119.00 |
| mean_dots_eaten | 229.55 | 228.65 | -0.90 |
| mean_ghosts_eaten | 8.00 | 8.20 | +0.20 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 63.35 | 64.54 | +1.19 |
| mean_steps | 1082.65 | 1091.25 | +8.60 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
