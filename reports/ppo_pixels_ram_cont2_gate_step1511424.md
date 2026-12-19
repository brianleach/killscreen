# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont2/step_1511424.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 18:56:32
- verdict: PROMOTE candidate (candidate better on mean_score (3980.000 vs 2390.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2390.00 | 3980.00 | +1590.00 |
| mean_dots_eaten | 163.00 | 182.00 | +19.00 |
| mean_ghosts_eaten | 2.00 | 5.00 | +3.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1790.00 | 3380.00 | +1590.00 |
| mean_steps | 989.00 | 1125.00 | +136.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
