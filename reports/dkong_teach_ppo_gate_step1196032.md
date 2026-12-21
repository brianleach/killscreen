# Champion/candidate gate

- candidate: checkpoints/dkong_teach_ppo/step_1196032.pt
- champion: checkpoints/dkong_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 17:04:45
- verdict: PROMOTE candidate (candidate better on mean_score (385.000 vs 335.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 335.00 | 385.00 | +50.00 |
| mean_dots_eaten | 0.00 | 0.00 | +0.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 286.50 | 337.10 | +50.60 |
| mean_steps | 880.10 | 867.00 | -13.10 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
