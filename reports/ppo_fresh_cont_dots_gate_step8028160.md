# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_8028160.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 05:24:30
- verdict: PROMOTE candidate (candidate better on mean_score (6247.500 vs 6143.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6143.50 | 6247.50 | +104.00 |
| mean_dots_eaten | 221.05 | 220.85 | -0.20 |
| mean_ghosts_eaten | 7.05 | 7.20 | +0.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 99.49 | 100.49 | +1.00 |
| mean_steps | 1016.00 | 994.75 | -21.25 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
