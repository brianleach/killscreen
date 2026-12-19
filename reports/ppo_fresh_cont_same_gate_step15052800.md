# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_15052800.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 07:42:09
- verdict: KEEP champion (candidate worse on mean_score (6428.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 6428.50 | -190.50 |
| mean_dots_eaten | 226.60 | 222.35 | -4.25 |
| mean_ghosts_eaten | 7.70 | 7.35 | -0.35 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 58.14 | -1.91 |
| mean_steps | 1124.50 | 1062.05 | -62.45 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
