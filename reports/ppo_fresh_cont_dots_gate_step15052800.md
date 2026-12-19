# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_15052800.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 07:41:06
- verdict: KEEP champion (candidate worse on mean_score (6501.500 vs 6646.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6646.00 | 6501.50 | -144.50 |
| mean_dots_eaten | 227.30 | 228.25 | +0.95 |
| mean_ghosts_eaten | 7.70 | 7.35 | -0.35 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 105.77 | 104.51 | -1.25 |
| mean_steps | 999.90 | 1020.50 | +20.60 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
