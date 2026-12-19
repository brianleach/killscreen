# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_19066880.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 10:08:55
- verdict: PROMOTE candidate (candidate better on mean_score (7069.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 7069.50 | +450.50 |
| mean_dots_eaten | 226.60 | 228.65 | +2.05 |
| mean_ghosts_eaten | 7.70 | 8.20 | +0.50 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 64.54 | +4.50 |
| mean_steps | 1124.50 | 1091.25 | -33.25 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
