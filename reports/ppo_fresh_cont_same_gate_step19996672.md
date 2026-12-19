# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_19996672.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 09:51:49
- verdict: KEEP champion (candidate worse on mean_score (7050.000 vs 7069.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 7069.50 | 7050.00 | -19.50 |
| mean_dots_eaten | 228.65 | 229.50 | +0.85 |
| mean_ghosts_eaten | 8.20 | 8.25 | +0.05 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 64.54 | 64.35 | -0.20 |
| mean_steps | 1091.25 | 1090.05 | -1.20 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
