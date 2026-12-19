# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_12042240.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 06:43:09
- verdict: PROMOTE candidate (candidate better on mean_score (6646.000 vs 6491.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6491.00 | 6646.00 | +155.00 |
| mean_dots_eaten | 226.20 | 227.30 | +1.10 |
| mean_ghosts_eaten | 7.55 | 7.70 | +0.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 104.00 | 105.77 | +1.77 |
| mean_steps | 1005.10 | 999.90 | -5.20 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
