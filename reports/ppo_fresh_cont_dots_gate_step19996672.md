# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_19996672.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 09:57:54
- verdict: KEEP champion (candidate worse on mean_score (6712.500 vs 6777.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6777.00 | 6712.50 | -64.50 |
| mean_dots_eaten | 230.20 | 230.75 | +0.55 |
| mean_ghosts_eaten | 7.85 | 7.75 | -0.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 107.66 | 107.12 | -0.54 |
| mean_steps | 1016.80 | 1034.80 | +18.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
