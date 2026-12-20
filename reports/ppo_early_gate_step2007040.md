# Champion/candidate gate

- candidate: checkpoints/ppo_early/step_2007040.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 23:30:25
- verdict: KEEP champion (candidate worse on mean_highest_level (1.500 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.50 | -0.45 |
| mean_score | 4826.00 | 3647.00 | -1179.00 |
| mean_dots_eaten | 375.30 | 302.40 | -72.90 |
| mean_ghosts_eaten | 3.15 | 1.85 | -1.30 |
| mean_levels_cleared | 0.95 | 0.50 | -0.45 |
| mean_return | 150.92 | 105.48 | -45.44 |
| mean_steps | 1423.35 | 1262.05 | -161.30 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
