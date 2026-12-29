# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v3/step_1777664.pt
- champion: /tmp/opencode/pr-pacman-local/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-29 02:51:18
- verdict: KEEP champion (candidate worse on cleared (0.000 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 0 | -1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.00 | -0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.00 | +0.10 |
| mean_steps | 2364.40 | 3675.10 | +1310.70 |
| mean_score | 3300.50 | 3347.50 | +47.00 |
| mean_dots_eaten | 193.20 | 150.90 | -42.30 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 205.90 | +76.70 |
| mean_missed_turn_candidates | 29.45 | 39.60 | +10.15 |
