# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v3/step_2285568.pt
- champion: /tmp/opencode/pr-pacman-local/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-29 03:22:23
- verdict: KEEP champion (candidate worse on cleared (0.000 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 0 | -1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.00 | -0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.15 | +0.25 |
| mean_steps | 2364.40 | 4596.75 | +2232.35 |
| mean_score | 3300.50 | 5146.50 | +1846.00 |
| mean_dots_eaten | 193.20 | 155.60 | -37.60 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 270.90 | +141.70 |
| mean_missed_turn_candidates | 29.45 | 43.90 | +14.45 |
