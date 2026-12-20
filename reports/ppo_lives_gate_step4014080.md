# Champion/candidate gate

- candidate: checkpoints/ppo_lives/step_4014080.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 21:44:35
- verdict: KEEP champion (candidate worse on mean_highest_level (1.850 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.85 | -0.10 |
| mean_score | 4826.00 | 4685.50 | -140.50 |
| mean_dots_eaten | 375.30 | 372.85 | -2.45 |
| mean_ghosts_eaten | 3.15 | 3.00 | -0.15 |
| mean_levels_cleared | 0.95 | 0.85 | -0.10 |
| mean_return | 150.92 | 145.24 | -5.68 |
| mean_steps | 1423.35 | 1515.00 | +91.65 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
