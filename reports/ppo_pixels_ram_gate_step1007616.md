# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram/step_1007616.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 17:03:49
- verdict: PROMOTE candidate (candidate better on mean_score (100.000 vs 70.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 70.00 | 100.00 | +30.00 |
| mean_dots_eaten | 7.00 | 10.00 | +3.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | -530.00 | -500.00 | +30.00 |
| mean_steps | 809.00 | 701.00 | -108.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
