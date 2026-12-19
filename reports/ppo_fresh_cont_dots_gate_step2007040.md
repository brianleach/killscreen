# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_2007040.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 03:26:54
- verdict: PROMOTE candidate (candidate better on mean_score (5931.500 vs 5606.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 5606.50 | 5931.50 | +325.00 |
| mean_dots_eaten | 215.35 | 223.85 | +8.50 |
| mean_ghosts_eaten | 6.40 | 6.50 | +0.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 92.98 | 97.93 | +4.95 |
| mean_steps | 1052.90 | 1081.40 | +28.50 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
