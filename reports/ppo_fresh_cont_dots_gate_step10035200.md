# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_10035200.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 06:03:47
- verdict: PROMOTE candidate (candidate better on mean_score (6491.000 vs 6287.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6287.50 | 6491.00 | +203.50 |
| mean_dots_eaten | 227.45 | 226.20 | -1.25 |
| mean_ghosts_eaten | 7.05 | 7.55 | +0.50 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 102.21 | 104.00 | +1.78 |
| mean_steps | 1026.95 | 1005.10 | -21.85 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
