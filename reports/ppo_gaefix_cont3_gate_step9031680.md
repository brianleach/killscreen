# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_9031680.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 02:28:06
- verdict: KEEP champion (candidate worse on mean_score (2808.500 vs 2829.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2829.00 | 2808.50 | -20.50 |
| mean_dots_eaten | 190.40 | 194.55 | +4.15 |
| mean_ghosts_eaten | 2.60 | 2.55 | -0.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 2214.00 | 2193.50 | -20.50 |
| mean_steps | 980.00 | 959.65 | -20.35 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
