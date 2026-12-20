# Champion/candidate gate

- candidate: checkpoints/ppo_maze/step_1007616.pt
- champion: checkpoints/pacman_clear_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-20 13:42:27
- verdict: KEEP champion (candidate worse on mean_highest_level (2.150 vs 2.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 2.30 | 2.15 | -0.15 |
| mean_score | 6478.50 | 5884.50 | -594.00 |
| mean_dots_eaten | 530.35 | 469.45 | -60.90 |
| mean_ghosts_eaten | 3.40 | 3.35 | -0.05 |
| mean_levels_cleared | 1.30 | 1.15 | -0.15 |
| mean_return | 217.75 | 191.68 | -26.07 |
| mean_steps | 2304.55 | 1958.90 | -345.65 |
| max_highest_level | 4.00 | 3.00 | -1.00 |
