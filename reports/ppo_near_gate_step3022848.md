# Champion/candidate gate

- candidate: checkpoints/ppo_near/step_3022848.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 17:05:44
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.550 vs 1.400))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.40 | 1.55 | +0.15 |
| mean_score | 2981.50 | 3288.50 | +307.00 |
| mean_dots_eaten | 260.65 | 286.95 | +26.30 |
| mean_ghosts_eaten | 1.00 | 1.15 | +0.15 |
| mean_levels_cleared | 0.40 | 0.55 | +0.15 |
| mean_return | 87.99 | 103.54 | +15.55 |
| mean_steps | 1229.85 | 1273.30 | +43.45 |
| max_highest_level | 2.00 | 2.00 | +0.00 |
