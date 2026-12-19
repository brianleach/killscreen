# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_12042240.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 06:44:04
- verdict: KEEP champion (candidate worse on mean_score (6592.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 6592.50 | -26.50 |
| mean_dots_eaten | 226.60 | 222.55 | -4.05 |
| mean_ghosts_eaten | 7.70 | 7.50 | -0.20 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 59.77 | -0.27 |
| mean_steps | 1124.50 | 1044.20 | -80.30 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
