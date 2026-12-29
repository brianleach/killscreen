# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_2m/step_1007616.pt
- champion: /tmp/opencode/wt-pacman-gate/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 20:32:01
- verdict: PROMOTE candidate (candidate better on mean_steps (664.050 vs 594.600))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.00 | +0.00 |
| mean_steps | 594.60 | 664.05 | +69.45 |
| mean_score | 924.00 | 1413.50 | +489.50 |
| mean_dots_eaten | 58.95 | 135.10 | +76.15 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 11.60 | 19.20 | +7.60 |
| mean_missed_turn_candidates | 5.05 | 5.80 | +0.75 |
