# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_5017600.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 04:26:24
- verdict: PROMOTE candidate (candidate better on mean_score (6143.500 vs 5986.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 5986.50 | 6143.50 | +157.00 |
| mean_dots_eaten | 222.55 | 221.05 | -1.50 |
| mean_ghosts_eaten | 6.75 | 7.05 | +0.30 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 98.22 | 99.49 | +1.27 |
| mean_steps | 1067.20 | 1016.00 | -51.20 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
