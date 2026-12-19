# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_9998336.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 02:46:23
- verdict: KEEP champion (candidate worse on mean_score (2823.500 vs 2829.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2829.00 | 2823.50 | -5.50 |
| mean_dots_eaten | 190.40 | 196.85 | +6.45 |
| mean_ghosts_eaten | 2.60 | 2.50 | -0.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 2214.00 | 2208.50 | -5.50 |
| mean_steps | 980.00 | 951.80 | -28.20 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
