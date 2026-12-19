# Champion/candidate gate

- candidate: checkpoints/ppo_practice/step_3022848.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 14:18:13
- verdict: KEEP champion (candidate worse on mean_highest_level (1.250 vs 1.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.30 | 1.25 | -0.05 |
| mean_score | 7397.00 | 7213.00 | -184.00 |
| mean_dots_eaten | 269.40 | 265.80 | -3.60 |
| mean_ghosts_eaten | 8.50 | 8.35 | -0.15 |
| mean_levels_cleared | 0.30 | 0.25 | -0.05 |
| mean_return | 83.12 | 79.49 | -3.62 |
| mean_steps | 1211.40 | 1192.85 | -18.55 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
