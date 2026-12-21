# Champion/candidate gate

- candidate: checkpoints/dkong_teach_ppo/step_0802816.pt
- champion: checkpoints/dkong_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-21 16:53:49
- verdict: KEEP champion (tie on all gate metrics; champion kept)

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 335.00 | 335.00 | +0.00 |
| mean_dots_eaten | 0.00 | 0.00 | +0.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 286.50 | 277.60 | -8.90 |
| mean_steps | 880.10 | 847.25 | -32.85 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
