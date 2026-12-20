# Champion/candidate gate

- candidate: checkpoints/ppo_lives/step_1003520.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 20:50:06
- verdict: KEEP champion (candidate worse on mean_highest_level (1.800 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.80 | -0.15 |
| mean_score | 4826.00 | 4540.50 | -285.50 |
| mean_dots_eaten | 375.30 | 364.35 | -10.95 |
| mean_ghosts_eaten | 3.15 | 2.65 | -0.50 |
| mean_levels_cleared | 0.95 | 0.80 | -0.15 |
| mean_return | 150.92 | 140.00 | -10.92 |
| mean_steps | 1423.35 | 1446.30 | +22.95 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
