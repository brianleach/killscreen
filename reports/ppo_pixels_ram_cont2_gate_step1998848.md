# Champion/candidate gate

- candidate: checkpoints/ppo_pixels_ram_cont2/step_1998848.pt
- champion: checkpoints/champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 19:07:17
- verdict: KEEP champion (candidate worse on mean_score (2420.000 vs 3980.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 3980.00 | 2420.00 | -1560.00 |
| mean_dots_eaten | 182.00 | 186.00 | +4.00 |
| mean_ghosts_eaten | 5.00 | 2.00 | -3.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 3380.00 | 1820.00 | -1560.00 |
| mean_steps | 1125.00 | 902.00 | -223.00 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
