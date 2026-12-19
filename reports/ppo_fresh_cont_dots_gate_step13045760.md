# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_13045760.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 07:02:33
- verdict: KEEP champion (candidate worse on mean_score (6495.000 vs 6646.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6646.00 | 6495.00 | -151.00 |
| mean_dots_eaten | 227.30 | 226.20 | -1.10 |
| mean_ghosts_eaten | 7.70 | 7.50 | -0.20 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 105.77 | 104.04 | -1.73 |
| mean_steps | 999.90 | 1006.05 | +6.15 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
