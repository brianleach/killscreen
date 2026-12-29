# Champion/candidate gate

- candidate: /home/bleach/code/killscreen/runs/sim_rl_l21_2m/step_1998848.pt
- champion: /tmp/opencode/wt-pacman-gate/checkpoints/pacman_sim_rl_champion.pt
- seeds: 20 held-out episodes (800100..800119)
- levels: 21
- mode: greedy
- sticky: 0.25
- start delay max frames: 30
- date: 2026-12-28 20:46:35
- verdict: PROMOTE candidate (candidate better on mean_steps (724.350 vs 721.700))

| metric | champion | candidate | delta |
|---|---:|---:|---:|
| cleared | 0 | 0 | +0.00 |
| games | 20 | 20 | +0.00 |
| clear_rate | 0.00 | 0.00 | +0.00 |
| zero_death_clears | 0 | 0 | +0.00 |
| mean_lives_lost | 3.00 | 3.00 | +0.00 |
| mean_steps | 721.70 | 724.35 | +2.65 |
| mean_score | 1734.50 | 1813.50 | +79.00 |
| mean_dots_eaten | 162.80 | 149.30 | -13.50 |
| mean_ghosts_eaten | 0.00 | 0.00 | +0.00 |
| mean_sticky_overrides | 21.00 | 18.95 | -2.05 |
| mean_missed_turn_candidates | 4.60 | 4.45 | -0.15 |
