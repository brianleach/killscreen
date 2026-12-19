# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont2/step_0503808.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 18:34:21
- verdict: PROMOTE candidate (candidate better on mean_score (2390.000 vs 2370.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2370.00 | 2390.00 | +20.00 |
| mean_dots_eaten | 185.00 | 163.00 | -22.00 |
| mean_ghosts_eaten | 2.00 | 2.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1770.00 | 1790.00 | +20.00 |
| mean_steps | 926.00 | 989.00 | +63.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
