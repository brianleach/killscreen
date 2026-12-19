# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_1003520.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-18 23:52:31
- verdict: PROMOTE candidate (candidate better on mean_score (2444.500 vs 2196.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2196.50 | 2444.50 | +248.00 |
| mean_dots_eaten | 171.55 | 174.55 | +3.00 |
| mean_ghosts_eaten | 1.55 | 1.90 | +0.35 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1581.50 | 1829.50 | +248.00 |
| mean_steps | 922.45 | 985.35 | +62.90 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
