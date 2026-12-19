# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_11038720.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 06:23:29
- verdict: KEEP champion (candidate worse on mean_score (5623.500 vs 6491.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6491.00 | 5623.50 | -867.50 |
| mean_dots_eaten | 226.20 | 218.25 | -7.95 |
| mean_ghosts_eaten | 7.55 | 6.50 | -1.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 104.00 | 93.73 | -10.26 |
| mean_steps | 1005.10 | 987.35 | -17.75 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
