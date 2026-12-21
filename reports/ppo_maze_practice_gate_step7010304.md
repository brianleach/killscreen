# Champion/candidate gate

- candidate: checkpoints/ppo_maze_practice/step_7010304.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 10:38:41
- verdict: PROMOTE candidate (candidate better on mean_highest_level (2.450 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.45 | +0.15 |
| mean_score | 6478.50 | 6786.50 | +308.00 |
| mean_dots_eaten | 530.35 | 555.15 | +24.80 |
| mean_ghosts_eaten | 3.40 | 3.75 | +0.35 |
| mean_levels_cleared | 1.30 | 1.45 | +0.15 |
| mean_return | 217.75 | 233.64 | +15.89 |
| mean_steps | 2304.55 | 2302.45 | -2.10 |
| max_highest_level | 4.00 | 4.00 | +0.00 |
