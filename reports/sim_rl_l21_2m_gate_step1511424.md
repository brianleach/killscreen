# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_2m/step_1511424.pt
- champion: /tmp/opencode/wt-pacman-gate/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 20:34:56
- verdict: PROMOTE candidate (candidate better on mean_steps (688.850 vs 688.100))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.00 | +0.00 |
| mean_steps | 688.10 | 688.85 | +0.75 |
| mean_score | 1608.00 | 1719.00 | +111.00 |
| mean_dots_eaten | 153.35 | 139.65 | -13.70 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 15.55 | 16.85 | +1.30 |
| mean_missed_turn_candidates | 5.10 | 5.35 | +0.25 |
