# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v2/step_1523712.pt
- champion: /tmp/opencode/wt-pacman-integration/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 22:28:40
- verdict: PROMOTE candidate (candidate better on cleared (1.000 vs 0.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 1 | +1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.05 | +0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 2.90 | -0.10 |
| mean_steps | 1694.25 | 2364.40 | +670.15 |
| mean_score | 1718.50 | 3300.50 | +1582.00 |
| mean_dots_eaten | 161.60 | 193.20 | +31.60 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 68.35 | 129.20 | +60.85 |
| mean_missed_turn_candidates | 16.20 | 29.45 | +13.25 |
