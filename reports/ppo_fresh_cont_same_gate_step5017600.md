# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_5017600.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 04:26:53
- verdict: KEEP champion (candidate worse on mean_score (5484.500 vs 6619.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6619.00 | 5484.50 | -1134.50 |
| mean_dots_eaten | 226.60 | 218.35 | -8.25 |
| mean_ghosts_eaten | 7.70 | 6.10 | -1.60 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 60.04 | 48.70 | -11.34 |
| mean_steps | 1124.50 | 1055.70 | -68.80 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
