# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_19066880.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:58:37
- verdict: KEEP champion (candidate worse on mean_score (6580.500 vs 6777.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6777.00 | 6580.50 | -196.50 |
| mean_dots_eaten | 230.20 | 229.55 | -0.65 |
| mean_ghosts_eaten | 7.85 | 7.65 | -0.20 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 107.66 | 105.56 | -2.10 |
| mean_steps | 1016.80 | 1020.05 | +3.25 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
