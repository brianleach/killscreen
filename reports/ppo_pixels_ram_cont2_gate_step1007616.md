# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont2/step_1007616.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 18:45:26
- verdict: KEEP champion (candidate worse on mean_score (2360.000 vs 2390.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2390.00 | 2360.00 | -30.00 |
| mean_dots_eaten | 163.00 | 180.00 | +17.00 |
| mean_ghosts_eaten | 2.00 | 2.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1790.00 | 1760.00 | -30.00 |
| mean_steps | 989.00 | 999.00 | +10.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
