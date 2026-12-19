# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_cont_dots/step_7024640.pt
- champion: checkpoints/pacman_dots_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 05:05:23
- verdict: KEEP champion (candidate worse on mean_score (5908.500 vs 6143.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 6143.50 | 5908.50 | -235.00 |
| mean_dots_eaten | 221.05 | 224.75 | +3.70 |
| mean_ghosts_eaten | 7.05 | 6.55 | -0.50 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 99.49 | 97.88 | -1.61 |
| mean_steps | 1016.00 | 1028.50 | +12.50 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
