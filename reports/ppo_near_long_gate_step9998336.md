# Champion/candidate gate

- candidate: checkpoints/ppo_near_long/step_9998336.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 20:27:09
- verdict: KEEP champion (candidate worse on mean_highest_level (1.850 vs 1.950))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.95 | 1.85 | -0.10 |
| mean_score | 4826.00 | 4547.50 | -278.50 |
| mean_dots_eaten | 375.30 | 362.85 | -12.45 |
| mean_ghosts_eaten | 3.15 | 2.85 | -0.30 |
| mean_levels_cleared | 0.95 | 0.85 | -0.10 |
| mean_return | 150.92 | 142.08 | -8.84 |
| mean_steps | 1423.35 | 1374.90 | -48.45 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
