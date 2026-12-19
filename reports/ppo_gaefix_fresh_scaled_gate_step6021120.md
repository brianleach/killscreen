# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_6021120.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 01:27:44
- verdict: KEEP champion (candidate worse on mean_score (5116.000 vs 5474.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 5474.00 | 5116.00 | -358.00 |
| mean_dots_eaten | 200.50 | 211.30 | +10.80 |
| mean_ghosts_eaten | 6.60 | 6.50 | -0.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 48.59 | 45.01 | -3.58 |
| mean_steps | 1053.30 | 1023.70 | -29.60 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
