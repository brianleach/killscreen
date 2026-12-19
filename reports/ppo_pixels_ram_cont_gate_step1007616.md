# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont/step_1007616.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 17:46:21
- verdict: PROMOTE candidate (candidate better on mean_score (1640.000 vs 1100.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 1100.00 | 1640.00 | +540.00 |
| mean_dots_eaten | 102.00 | 152.00 | +50.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 500.00 | 1040.00 | +540.00 |
| mean_steps | 846.00 | 831.00 | -15.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
