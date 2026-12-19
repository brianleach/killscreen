# Champion/candidate gate

- candidate: checkpoints/ppo_clear/step_1007616.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 10:35:29
- verdict: KEEP champion (candidate worse on mean_highest_level (1.050 vs 1.150))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.15 | 1.05 | -0.10 |
| mean_score | 6811.50 | 6430.00 | -381.50 |
| mean_dots_eaten | 245.25 | 237.90 | -7.35 |
| mean_ghosts_eaten | 7.75 | 7.00 | -0.75 |
| mean_levels_cleared | 0.15 | 0.05 | -0.10 |
| mean_return | 68.40 | 60.97 | -7.43 |
| mean_steps | 1107.70 | 1099.40 | -8.30 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
