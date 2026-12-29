# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v2/step_1777664.pt
- champion: /tmp/opencode/wt-pacman-integration/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 22:45:46
- verdict: KEEP champion (candidate worse on cleared (0.000 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 0 | -1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.00 | -0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.10 | +0.20 |
| mean_steps | 2364.40 | 3193.60 | +829.20 |
| mean_score | 3300.50 | 4120.50 | +820.00 |
| mean_dots_eaten | 193.20 | 198.20 | +5.00 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 159.15 | +29.95 |
| mean_missed_turn_candidates | 29.45 | 28.75 | -0.70 |
