# Champion/candidate gate

- candidate: checkpoints/dkong_teach_ppo/step_0401408.pt
- champion: checkpoints/dkong_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 16:42:27
- verdict: PROMOTE candidate (candidate better on mean_score (335.000 vs 0.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 0.00 | 335.00 | +335.00 |
| mean_dots_eaten | 0.00 | 0.00 | +0.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 0.00 | 286.50 | +286.50 |
| mean_steps | 979.30 | 880.10 | -99.20 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
