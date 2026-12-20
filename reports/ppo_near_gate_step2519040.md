# Champion/candidate gate

- candidate: checkpoints/ppo_near/step_2519040.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 16:56:04
- verdict: KEEP champion (candidate worse on mean_highest_level (1.300 vs 1.400))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.40 | 1.30 | -0.10 |
| mean_score | 2981.50 | 2951.50 | -30.00 |
| mean_dots_eaten | 260.65 | 257.65 | -3.00 |
| mean_ghosts_eaten | 1.00 | 1.00 | +0.00 |
| mean_levels_cleared | 0.40 | 0.30 | -0.10 |
| mean_return | 87.99 | 81.98 | -6.01 |
| mean_steps | 1229.85 | 1142.25 | -87.60 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
