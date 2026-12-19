# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_area/step_3010560.pt
- champion: checkpoints/pacman_area_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 12:59:08
- verdict: KEEP champion (candidate worse on mean_score (2967.000 vs 3014.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 3014.00 | 2967.00 | -47.00 |
| mean_dots_eaten | 200.60 | 205.20 | +4.60 |
| mean_ghosts_eaten | 3.25 | 3.35 | +0.10 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 23.99 | 23.52 | -0.47 |
| mean_steps | 1017.45 | 1052.10 | +34.65 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
