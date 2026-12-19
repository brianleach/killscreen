# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_3010560.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 00:31:41
- verdict: KEEP champion (candidate worse on mean_score (2409.500 vs 2533.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2533.00 | 2409.50 | -123.50 |
| mean_dots_eaten | 181.50 | 187.85 | +6.35 |
| mean_ghosts_eaten | 2.10 | 1.65 | -0.45 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1918.00 | 1794.50 | -123.50 |
| mean_steps | 980.30 | 953.90 | -26.40 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
