# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v4/step_1777664.pt
- champion: /tmp/opencode/pr-pacman-local/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-29 05:36:04
- verdict: KEEP champion (candidate worse on cleared (0.000 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 0 | -1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.00 | -0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.05 | +0.15 |
| mean_steps | 2364.40 | 3512.45 | +1148.05 |
| mean_score | 3300.50 | 4721.00 | +1420.50 |
| mean_dots_eaten | 193.20 | 209.05 | +15.85 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 205.20 | +76.00 |
| mean_missed_turn_candidates | 29.45 | 38.15 | +8.70 |
