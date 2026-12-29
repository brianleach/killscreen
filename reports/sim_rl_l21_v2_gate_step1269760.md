# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v2/step_1269760.pt
- champion: /tmp/opencode/wt-pacman-integration/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 22:05:47
- verdict: KEEP champion (candidate worse on mean_lives_lost (3.100 vs 3.000))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.10 | +0.10 |
| mean_steps | 1694.25 | 3169.45 | +1475.20 |
| mean_score | 1718.50 | 5412.00 | +3693.50 |
| mean_dots_eaten | 161.60 | 180.75 | +19.15 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 68.35 | 158.85 | +90.50 |
| mean_missed_turn_candidates | 16.20 | 36.00 | +19.80 |
