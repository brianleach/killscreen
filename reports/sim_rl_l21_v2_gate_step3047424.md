# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v2/step_3047424.pt
- champion: /tmp/opencode/wt-pacman-integration/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-29 00:04:37
- verdict: KEEP champion (candidate worse on cleared (0.000 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 0 | -1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.00 | -0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.05 | +0.15 |
| mean_steps | 2364.40 | 3344.15 | +979.75 |
| mean_score | 3300.50 | 5257.00 | +1956.50 |
| mean_dots_eaten | 193.20 | 188.25 | -4.95 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 203.90 | +74.70 |
| mean_missed_turn_candidates | 29.45 | 36.75 | +7.30 |
