# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_2m/step_1763328.pt
- champion: /tmp/opencode/wt-pacman-gate/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 20:45:19
- verdict: PROMOTE candidate (candidate better on mean_steps (721.700 vs 688.850))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.00 | +0.00 |
| mean_steps | 688.85 | 721.70 | +32.85 |
| mean_score | 1719.00 | 1734.50 | +15.50 |
| mean_dots_eaten | 139.65 | 162.80 | +23.15 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 16.85 | 21.00 | +4.15 |
| mean_missed_turn_candidates | 5.35 | 4.60 | -0.75 |
