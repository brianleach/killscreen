# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v2/step_0761856.pt
- champion: /tmp/opencode/wt-pacman-integration/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 21:34:11
- verdict: PROMOTE candidate (candidate better on mean_dots_eaten (161.600 vs 149.300))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.00 | +0.00 |
| mean_steps | 724.35 | 1694.25 | +969.90 |
| mean_score | 1813.50 | 1718.50 | -95.00 |
| mean_dots_eaten | 149.30 | 161.60 | +12.30 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 18.95 | 68.35 | +49.40 |
| mean_missed_turn_candidates | 4.45 | 16.20 | +11.75 |
