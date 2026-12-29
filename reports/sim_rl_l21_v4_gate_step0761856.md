# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v4/step_0761856.pt
- champion: /tmp/opencode/pr-pacman-local/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-29 04:36:15
- verdict: KEEP champion (candidate worse on cleared (0.000 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 0 | -1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.00 | -0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.05 | +0.15 |
| mean_steps | 2364.40 | 3359.55 | +995.15 |
| mean_score | 3300.50 | 4594.00 | +1293.50 |
| mean_dots_eaten | 193.20 | 197.95 | +4.75 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 196.55 | +67.35 |
| mean_missed_turn_candidates | 29.45 | 37.70 | +8.25 |
