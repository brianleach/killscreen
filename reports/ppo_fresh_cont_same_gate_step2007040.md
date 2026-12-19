# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_2007040.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 03:27:22
- verdict: KEEP champion (candidate worse on mean_score (5286.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5286.50 | -1332.50 |
| mean_dots_eaten | 226.60 | 204.15 | -22.45 |
| mean_ghosts_eaten | 7.70 | 6.00 | -1.70 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 46.72 | -13.32 |
| mean_steps | 1124.50 | 1009.85 | -114.65 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
