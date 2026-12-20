# Champion/candidate gate

- candidate: checkpoints/ppo_lives/step_5017600.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 22:05:24
- verdict: KEEP champion (candidate worse on mean_highest_level (1.800 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.80 | -0.15 |
| mean_score | 4826.00 | 4691.00 | -135.00 |
| mean_dots_eaten | 375.30 | 368.40 | -6.90 |
| mean_ghosts_eaten | 3.15 | 3.25 | +0.10 |
| mean_levels_cleared | 0.95 | 0.80 | -0.15 |
| mean_return | 150.92 | 141.44 | -9.48 |
| mean_steps | 1423.35 | 1496.10 | +72.75 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
