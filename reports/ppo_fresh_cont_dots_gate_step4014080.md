# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_4014080.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 04:06:37
- verdict: PROMOTE candidate (candidate better on mean_score (5986.500 vs 5931.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 5931.50 | 5986.50 | +55.00 |
| mean_dots_eaten | 223.85 | 222.55 | -1.30 |
| mean_ghosts_eaten | 6.50 | 6.75 | +0.25 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 97.93 | 98.22 | +0.29 |
| mean_steps | 1081.40 | 1067.20 | -14.20 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
