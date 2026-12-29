# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v4/step_1269760.pt
- champion: /tmp/opencode/pr-pacman-local/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-29 05:05:53
- verdict: KEEP champion (candidate worse on cleared (0.000 vs 1.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 0 | -1.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.00 | -0.05 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.05 | +0.15 |
| mean_steps | 2364.40 | 3898.90 | +1534.50 |
| mean_score | 3300.50 | 5780.00 | +2479.50 |
| mean_dots_eaten | 193.20 | 191.35 | -1.85 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 225.30 | +96.10 |
| mean_missed_turn_candidates | 29.45 | 39.10 | +9.65 |
