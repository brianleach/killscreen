# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram/step_1511424.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 17:14:18
- verdict: PROMOTE candidate (candidate better on mean_score (830.000 vs 100.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 100.00 | 830.00 | +730.00 |
| mean_dots_eaten | 10.00 | 79.00 | +69.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | -500.00 | 230.00 | +730.00 |
| mean_steps | 701.00 | 701.00 | +0.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
