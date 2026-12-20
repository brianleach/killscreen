# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_1511424.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 13:45:46
- verdict: PROMOTE candidate (candidate better on mean_score (6511.000 vs 6478.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.30 | +0.00 |
| mean_score | 6478.50 | 6511.00 | +32.50 |
| mean_dots_eaten | 530.35 | 517.60 | -12.75 |
| mean_ghosts_eaten | 3.40 | 3.85 | +0.45 |
| mean_levels_cleared | 1.30 | 1.30 | +0.00 |
| mean_return | 217.75 | 214.70 | -3.05 |
| mean_steps | 2304.55 | 2160.65 | -143.90 |
| max_highest_level | 4.00 | 5.00 | +1.00 |
