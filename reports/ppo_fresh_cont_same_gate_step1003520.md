# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_1003520.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 03:07:30
- verdict: KEEP champion (candidate worse on mean_score (5489.000 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5489.00 | -1130.00 |
| mean_dots_eaten | 226.60 | 204.70 | -21.90 |
| mean_ghosts_eaten | 7.70 | 6.20 | -1.50 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 48.74 | -11.30 |
| mean_steps | 1124.50 | 1033.00 | -91.50 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
