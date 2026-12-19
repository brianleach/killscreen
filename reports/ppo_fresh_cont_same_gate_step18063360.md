# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_same/step_18063360.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 08:40:45
- verdict: KEEP champion (candidate worse on mean_score (6686.000 vs 6950.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6950.50 | 6686.00 | -264.50 |
| mean_dots_eaten | 229.55 | 228.30 | -1.25 |
| mean_ghosts_eaten | 8.00 | 7.75 | -0.25 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 63.35 | 60.71 | -2.64 |
| mean_steps | 1082.65 | 1063.90 | -18.75 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
