# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont/step_1511424.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 17:56:53
- verdict: PROMOTE candidate (candidate better on mean_score (2370.000 vs 1640.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 1640.00 | 2370.00 | +730.00 |
| mean_dots_eaten | 152.00 | 185.00 | +33.00 |
| mean_ghosts_eaten | 0.00 | 2.00 | +2.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1040.00 | 1770.00 | +730.00 |
| mean_steps | 831.00 | 926.00 | +95.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
