# Champion/candidate gate

- candidate: checkpoints/ppo_gaefix_cont3/step_2007040.pt
- champion: checkpoints/pacman_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 00:12:09
- verdict: PROMOTE candidate (candidate better on mean_score (2533.000 vs 2444.500))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2444.50 | 2533.00 | +88.50 |
| mean_dots_eaten | 174.55 | 181.50 | +6.95 |
| mean_ghosts_eaten | 1.90 | 2.10 | +0.20 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 1829.50 | 1918.00 | +88.50 |
| mean_steps | 985.35 | 980.30 | -5.05 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
