# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_13045760.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 07:03:30
- verdict: KEEP champion (candidate worse on mean_score (6158.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 6158.50 | -460.50 |
| mean_dots_eaten | 226.60 | 220.15 | -6.45 |
| mean_ghosts_eaten | 7.70 | 6.85 | -0.85 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 55.44 | -4.60 |
| mean_steps | 1124.50 | 1032.85 | -91.65 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
