# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_v4/step_1015808.pt
- champion: /tmp/opencode/pr-pacman-local/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-29 04:50:41
- verdict: KEEP champion (candidate worse on mean_lives_lost (3.000 vs 2.900))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 1 | 1 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.05 | 0.05 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 2.90 | 3.00 | +0.10 |
| mean_steps | 2364.40 | 3127.35 | +762.95 |
| mean_score | 3300.50 | 4385.00 | +1084.50 |
| mean_dots_eaten | 193.20 | 200.45 | +7.25 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 129.20 | 179.70 | +50.50 |
| mean_missed_turn_candidates | 29.45 | 32.55 | +3.10 |
