# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont/step_1998848.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 18:07:07
- verdict: KEEP champion (candidate worse on mean_score (1920.000 vs 2370.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2370.00 | 1920.00 | -450.00 |
| mean_dots_eaten | 185.00 | 160.00 | -25.00 |
| mean_ghosts_eaten | 2.00 | 1.00 | -1.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1770.00 | 1320.00 | -450.00 |
| mean_steps | 926.00 | 863.00 | -63.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
