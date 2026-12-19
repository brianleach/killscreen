# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_18063360.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 10:10:13
- verdict: KEEP champion (candidate worse on mean_score (6777.000 vs 7069.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 7069.50 | 6777.00 | -292.50 |
| mean_dots_eaten | 228.65 | 230.20 | +1.55 |
| mean_ghosts_eaten | 8.20 | 7.85 | -0.35 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 64.54 | 107.66 | +43.11 |
| mean_steps | 1091.25 | 1016.80 | -74.45 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
