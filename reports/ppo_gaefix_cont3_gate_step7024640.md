# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_7024640.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 01:49:10
- verdict: KEEP champion (candidate worse on mean_score (2729.000 vs 2829.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2829.00 | 2729.00 | -100.00 |
| mean_dots_eaten | 190.40 | 193.40 | +3.00 |
| mean_ghosts_eaten | 2.60 | 2.45 | -0.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 2214.00 | 2114.00 | -100.00 |
| mean_steps | 980.00 | 983.65 | +3.65 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
