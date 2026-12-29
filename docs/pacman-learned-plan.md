# Returning to Pac-Man: learned-agent plan

Status: planning only. Pac-Man training stays paused until the Donkey Kong work is finished.

## Goal

Produce a genuinely learned Pac-Man policy that reaches the level-256 kill screen in live
MAME under the same sticky-action conditions as the planner milestone. At evaluation time the
agent must act only through its learned network on observations; no planner rollouts, scripted
routes, recorded route files, or hand-written action selection. The existing Rust rollout
planner and route library remain benchmarks and data generators only.

## Why the previous result does not settle the question

- The level-256 kill screen was reached by a model-based search planner on a hand-built rules
  engine, not by a learned policy.
- The best learned policy cleared about 35 of 100 level-21 boards with 2.61 lives lost per
  board at sticky 0.25, and full games never passed level 8.
- Most earlier learned policies copied planner labels or planner routes. That is useful for
  bootstrapping, but it makes "is this AI?" a fair objection.

## Success criteria

Use held-out seeds that are never used for training or checkpoint selection. Report all
numbers with seeds, sticky probability, start-delay range, and whether evaluation is in the
simulator or MAME.

1. Level 21, sticky actions 0.25, start delay 0-30, simulator: at least 80 of 100 boards
   cleared with at most 0.50 lives lost per board; stretch goal 95 of 100.
2. Full-game simulator chain from level 1 through level 256: at least one clean seed reaches
   level 256 and several seeds reach it without planner help.
3. Live MAME confirmation on reserved seeds: the same policy clears level 21 and reaches the
   level-256 kill screen with matched per-seed outcomes against the simulator.
4. Ablation: policy performance without planner-labelled warm start (or clearly separated
   warm-start and RL-only results) so the contribution of learning is measurable.

## Phases

### Phase 0: freeze baselines and seeds

- Record the existing planner and learned-policy numbers as fixed baselines.
- Reserve fresh seed blocks for training diagnostics, checkpoint selection, and final test.
- Add an evaluation script that records per-board clears, deaths, missed-turn causes, and
  steps for a learned checkpoint without loading planner routes.
- Keep the MAME planner route harness intact for validation, but exclude it from policy
  evaluation paths.

### Phase 1: make the simulator a full-game RL environment

- Extend `SimPacmanEnv` to continue through level clear, intermission, death/respawn, fruit,
  extra lives, and level 2-256 instead of ending an episode at a board clear.
- Reuse the existing `sim_fullgame` state transitions and validate multi-level chains against
  MAME; intermissions only need to advance timing/score, not frame-exact cutscene actors.
- Add sticky-action and start-delay handling that is consistent across train/eval/MAME, plus
  deterministic seed streams per worker.
- Add an observation adapter for the chosen learned view and a compact action mask for legal
  turns. Keep full RAM ghost clocks available only if the view explicitly includes them.

### Phase 2: learn level 21 with RL, not routes

- Start from a randomly initialized recurrent policy (GRU or small transformer memory) over
  maze/turn features plus recent actions, with PPO and parallel simulator envs. Use a separate
  value network and GAE; include sticky-action noise during rollouts.
- Reward: dots and energizers, ghost-eaten bonuses, fruit, level clear bonus, death penalty,
  and small step cost. Use reward normalization and no planner action labels in the pure-RL
  track.
- Curriculum: begin with lower sticky probability and simpler ghost configurations, then
  raise sticky to 0.25 and randomize start delay. Generate near-death practice starts from
  the policy's own games (not planner rollouts).
- Use vectorized Rust envs and keep training on the local ROCm gfx1151 setup; measure env
  throughput before scaling and keep checkpoints/evals on disjoint seeds.
- Diagnose failures by category: missed turns from sticky input, cornering/turn timing,
  frightened-ghost hunting, ghost-house release timing, and endgame dot cleanup. Add
  observation features only when a failure is caused by missing information, not by
  hand-coded actions.

### Phase 3: beat the planner baseline without a planner

- Evaluate every checkpoint on the selection seed block; promote only on clears and lives
  lost, with steps as a tie-breaker.
- Compare against the planner and the previous imitation policy on identical seeds.
- Run an ablation without any planner imitation. If warm start is used, label it clearly and
  show how much pure PPO/RL improves it.
- Stop and reassess if the learned policy plateaus below 50 of 100 level-21 clears; inspect
  whether the view, action timing, or reward is the bottleneck before adding more compute.

### Phase 4: full-game chain and kill screen

- Train with a level curriculum from 1 to 21, weighting later boards while checking that
  early boards do not regress.
- Chain levels in the simulator from level 1 through 255/256; handle the level-256 kill-screen
  tilemap and score wrap using the existing validation data.
- Run live MAME closed-loop evaluation on reserved seeds, then confirm the kill screen in
  MAME. Save no runtime boards, traces, states, or route data in git.

### Phase 5: report and site

- Update `docs/pacman.html`, `docs/games/pac-man.md`, the README results table, and the
  results site only with measured, seed-labelled numbers.
- State plainly what is learned, what is search, what is feature engineering, and what was
  validated in MAME. Do not describe a planner result as a learned-agent result.

## Risks and guardrails

- Sticky actions make exact turn timing hard; the policy needs memory or explicit action
  timing features, and training must match evaluation sticky settings.
- The simulator's level-256 kill-screen continuation is validated only to the known mismatch
  point; keep final MAME confirmation mandatory.
- Avoid training/eval seed leakage and avoid using planner routes as evaluation fallbacks.
- Do not resume Pac-Man training until the Donkey Kong milestone is closed and the DK branch
  is in a clean state.
