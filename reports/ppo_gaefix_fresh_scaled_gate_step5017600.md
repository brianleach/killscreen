# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_5017600.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 01:08:11
- verdict: KEEP champion (candidate worse on mean_score (5179.500 vs 5474.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 5474.00 | 5179.50 | -294.50 |
| mean_dots_eaten | 200.50 | 203.85 | +3.35 |
| mean_ghosts_eaten | 6.60 | 5.85 | -0.75 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 48.59 | 45.65 | -2.95 |
| mean_steps | 1053.30 | 1064.25 | +10.95 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
