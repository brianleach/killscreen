# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_8028160.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 02:08:37
- verdict: KEEP champion (candidate worse on mean_score (2639.500 vs 2829.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2829.00 | 2639.50 | -189.50 |
| mean_dots_eaten | 190.40 | 195.45 | +5.05 |
| mean_ghosts_eaten | 2.60 | 2.20 | -0.40 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 2214.00 | 2024.50 | -189.50 |
| mean_steps | 980.00 | 1011.60 | +31.60 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
