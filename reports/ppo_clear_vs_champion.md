# Champion/candidate gate

- candidate: checkpoints/ppo_clear/step_0503808.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 10:32:22
- verdict: PROMOTE candidate (candidate better on mean_highest_level (1.150 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.15 | +0.15 |
| mean_score | 7069.50 | 6811.50 | -258.00 |
| mean_dots_eaten | 228.65 | 245.25 | +16.60 |
| mean_ghosts_eaten | 8.20 | 7.75 | -0.45 |
| mean_levels_cleared | 0.00 | 0.15 | +0.15 |
| mean_return | 64.54 | 68.40 | +3.85 |
| mean_steps | 1091.25 | 1107.70 | +16.45 |
| max_highest_level | 1.00 | 2.00 | +1.00 |
