# Champion/candidate gate

- candidate: checkpoints/ppo_practice/step_1007616.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 13:42:31
- verdict: KEEP champion (candidate worse on mean_highest_level (1.150 vs 1.200))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.20 | 1.15 | -0.05 |
| mean_score | 7264.50 | 7020.50 | -244.00 |
| mean_dots_eaten | 257.15 | 248.35 | -8.80 |
| mean_ghosts_eaten | 8.40 | 8.10 | -0.30 |
| mean_levels_cleared | 0.20 | 0.15 | -0.05 |
| mean_return | 74.66 | 69.43 | -5.23 |
| mean_steps | 1136.85 | 1120.55 | -16.30 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
