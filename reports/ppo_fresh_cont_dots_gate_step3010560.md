# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_3010560.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 03:46:44
- verdict: KEEP champion (candidate worse on mean_score (5682.000 vs 5931.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 5931.50 | 5682.00 | -249.50 |
| mean_dots_eaten | 223.85 | 222.50 | -1.35 |
| mean_ghosts_eaten | 6.50 | 6.35 | -0.15 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 97.93 | 95.17 | -2.76 |
| mean_steps | 1081.40 | 1056.55 | -24.85 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
