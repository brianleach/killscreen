# Champion/candidate gate

- candidate: checkpoints/ppo_fresh_area/step_2007040.pt
- champion: checkpoints/pacman_area_champion.pt
- seeds: 20 held-out episodes (10000..10019)
- date: 2026-12-19 12:40:34
- verdict: PROMOTE candidate (candidate better on mean_score (3014.000 vs 2245.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| mean_highest_level | 1.00 | 1.00 | +0.00 |
| mean_score | 2245.00 | 3014.00 | +769.00 |
| mean_dots_eaten | 165.60 | 200.60 | +35.00 |
| mean_ghosts_eaten | 1.90 | 3.25 | +1.35 |
| mean_levels_cleared | 0.00 | 0.00 | +0.00 |
| mean_return | 16.30 | 23.99 | +7.69 |
| mean_steps | 977.00 | 1017.45 | +40.45 |
| max_highest_level | 1.00 | 1.00 | +0.00 |
