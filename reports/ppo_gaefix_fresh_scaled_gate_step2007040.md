# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_fresh_scaled/step_2007040.pt
- champion: checkpoints/pacman_scaled_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 00:10:12
- verdict: PROMOTE candidate (candidate better on mean_score (3113.000 vs 2783.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2783.50 | 3113.00 | +329.50 |
| mean_dots_eaten | 182.45 | 186.80 | +4.35 |
| mean_ghosts_eaten | 3.25 | 4.00 | +0.75 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 21.69 | 24.98 | +3.29 |
| mean_steps | 988.90 | 995.80 | +6.90 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
