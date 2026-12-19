# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram/step_1998848.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 17:24:27
- verdict: PROMOTE candidate (candidate better on mean_score (1030.000 vs 830.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 830.00 | 1030.00 | +200.00 |
| mean_dots_eaten | 79.00 | 99.00 | +20.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 230.00 | 430.00 | +200.00 |
| mean_steps | 701.00 | 647.00 | -54.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
