# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_16056320.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:01:51
- verdict: KEEP champion (candidate worse on mean_score (6487.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 6487.50 | -131.50 |
| mean_dots_eaten | 226.60 | 226.25 | -0.35 |
| mean_ghosts_eaten | 7.70 | 7.70 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 58.72 | -1.32 |
| mean_steps | 1124.50 | 1056.60 | -67.90 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
