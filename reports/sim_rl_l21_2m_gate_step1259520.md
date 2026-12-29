# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_2m/step_1259520.pt
- champion: /tmp/opencode/wt-pacman-gate/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 20:33:27
- verdict: PROMOTE candidate (candidate better on mean_steps (688.100 vs 664.050))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.00 | +0.00 |
| mean_steps | 664.05 | 688.10 | +24.05 |
| mean_score | 1413.50 | 1608.00 | +194.50 |
| mean_dots_eaten | 135.10 | 153.35 | +18.25 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 19.20 | 15.55 | -3.65 |
| mean_missed_turn_candidates | 5.80 | 5.10 | -0.70 |
