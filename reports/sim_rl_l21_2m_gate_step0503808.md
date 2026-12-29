# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_2m/step_0503808.pt
- champion: /tmp/opencode/wt-pacman-gate/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 20:29:06
- verdict: KEEP champion (candidate worse on mean_steps (584.350 vs 594.600))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.00 | +0.00 |
| mean_steps | 594.60 | 584.35 | -10.25 |
| mean_score | 924.00 | 475.50 | -448.50 |
| mean_dots_eaten | 58.95 | 44.70 | -14.25 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 11.60 | 7.35 | -4.25 |
| mean_missed_turn_candidates | 5.05 | 1.85 | -3.20 |
