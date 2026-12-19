# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_17059840.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:19:59
- verdict: KEEP champion (candidate worse on mean_score (6600.000 vs 6646.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6646.00 | 6600.00 | -46.00 |
| mean_dots_eaten | 227.30 | 228.50 | +1.20 |
| mean_ghosts_eaten | 7.70 | 7.75 | +0.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 105.77 | 105.55 | -0.22 |
| mean_steps | 999.90 | 1011.15 | +11.25 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
