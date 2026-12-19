# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont/step_0503808.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 17:35:49
- verdict: PROMOTE candidate (candidate better on mean_score (1100.000 vs 1030.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 1030.00 | 1100.00 | +70.00 |
| mean_dots_eaten | 99.00 | 102.00 | +3.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 430.00 | 500.00 | +70.00 |
| mean_steps | 647.00 | 846.00 | +199.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
