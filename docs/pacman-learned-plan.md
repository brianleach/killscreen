# Returning to Pac-Man: learned-agent plan

Status: Pac-Man work is paused. The L21+ learned-prior plus Gumbel search prototype failed its stop rule and is stopped. The blocked-direction buffer view cleared 98/100 selection seeds in the simulator with 0.52 lives lost, 93/100 untouched final-test seeds in the simulator with 0.62 (no saved record of that test), and 83 of 100 other games in live MAME ([table](games/pac-man.md#the-same-games-in-live-mame)). Clear targets passed; lives lost is close to but above 0.50. Post-pause gates showed the MAME-missing fields matter, failures cluster by seed, a residual MLP helps from scratch but does not beat the selected MLP, and a simple spatial-grid hybrid did not reduce deaths. The canonical live-MAME deployment view is now the MAME-fallback view, with the retrained fallback checkpoint `data/checkpoints/pac21_mame_fallback_best.pt` (91/100 selection clears, 0.70 lives, in the simulator).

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
- Most earlier learned policies copied planner labels or planner routes. That is legitimate
  guided learning, the same way a human learns from a strategy guide or an expert video, as
  long as the learned network acts alone at evaluation time. Report guided and pure-RL
  results separately so the contribution of each is clear.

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

## Results so far (December 28-29, 2026)

All numbers below are greedy play in the simulator at level 21, sticky actions 0.25, start delay
0-30, except where live MAME is named. The final test block 800200-800299 was used once, for the
selected buffer checkpoint.

- **Old learned baseline** (`checkpoints/pac21_sticky_best.pt`): 32 of 100 selection seeds
  cleared, 2.63 lives lost per game, 228.3 dots, 3,491 score, 1,494 steps. This checkpoint
  started from planner/DAgger-derived weights, so it is not a pure-RL baseline.
- **Pure RL v1** (2M steps, recurrent PPO, `maze_turns`): 0 of 20 selection seeds cleared.
  Diagnosis found two shaped-reward bugs: terminal deaths often paid no death penalty, and
  single-level clears never paid the clear bonus. Both are fixed.
- **Pure RL v2** (4M steps, corrected reward, near-deaths 0.75, curriculum warmup 0.25):
  best checkpoint `step_1523712.pt` cleared 1 of 20 gate seeds and 1 of 100 selection seeds,
  with 3.02 lives lost, 190.2 dots, 4,219 score, and 2,537 steps. Later checkpoints regressed
  to 0 clears.
- **Pure RL v3** (resume from v2 champion into the 172-value `maze_turns_actions` view,
  fixed sticky 0.25 and delay 30, near-deaths 0.3, gamma 0.999, reward clip 20, step cost
  -0.05): every checkpoint had 0 of 20 selection clears.
- **Pure RL v4** (resume from v2 champion into `maze_turns_actions`, conservative v2 reward
  settings, learning rate 1e-4): best checkpoint matched 1 of 20 clears but did not beat the
  v2 champion; later checkpoints had 0 clears.
- **Planner-guided DAgger (December 29)**: recorded 576 pure early-turn planner games on
  new training seeds (576/576 cleared) plus 12 DAgger correction rounds with the policy
  playing 80% of turns while the planner labelled every live step. The 280-value
  `maze_turns_actions_history` view gave the copy explicit buffered direction, requested and
  played actions, sticky override, pause, cornering, and a 6-step action history. The best
  checkpoint, `pac21_guided_history_round12.pt`, cleared 82 of 100 selection seeds with 44
  zero-death clears, 1.09 lives lost per game, 239.2 dots, 2,615.5 score, and 956 steps.
  This is a guided learned policy, not planner play at evaluation time. It never played the
  final test block or live MAME. Lives lost is still above the 0.50 target.
- **PPO fine-tune from round 12** (500k steps, game reward only, near-deaths 0.8): best
  checkpoint `step_0102400.pt` cleared 83 of 100 selection seeds with 1.13 lives lost and 38
  zero-death clears. Later checkpoints collapsed to 0-7 diagnostics clears. This did not
  clearly reduce lives lost, so round 12 remains the clean-play champion.
- **Blocked-direction buffer guided DAgger (December 29)**: recorded 576 pure early-turn
  planner games on training seeds 840000-840575 with the 300-value
  `maze_turns_actions_history_buffer` view (576/576 cleared), then eight buffer-view DAgger
  rounds of 128 games each. The default score temperature 4.0 reached 88/100 selection clears
  with 0.86 lives lost. Sharpening the planner-score softmax temperature on the same data
  gave the best result at temperature 1.0, all in the simulator: 98/100 selection clears, 63
  zero-death, 0.52 lives lost, 242.4 dots, 2,598.6 score and 881 steps. On untouched final-test seeds
  800200-800299, also in the simulator, it cleared 93/100 with 61 zero-death clears and 0.62
  lives lost (no saved record). Temperature 0.5 was close (96/100, 0.54 lives lost);
  temperatures 2.0 and later DAgger rounds were
  worse. The selected checkpoint is runtime `data/checkpoints/pac21_guided_buffer_best.pt`.
  Clear-rate targets were exceeded; lives lost is still slightly above 0.50. In live
  MAME it cleared 83 of 100 other games, where the simulator gave 91
  ([table](games/pac-man.md#the-same-games-in-live-mame)).
- **Negative guided results**: hard-example weighting on the 280-value history view regressed
  versus round 12 (50% hard share: 4/20 diagnostics, 10/20 selection clears; 15%: 14/20 and
  16/20). A first full-game chain copy used 32 chain teacher games (32/32 cleared levels 1 to
  21, 4 lives lost in 452,637 rows) and failed to generalize: 0/20 diagnostics games reached
  level 21, mean level 1.15, and it regressed level 21 to 7/20 clears. Longer buffer
  fine-tuning did not beat the selected checkpoint.

### Diagnosis

The four pure RL runs above had a fault in the trainer, found in review on December 31, 2026 and
mended since. It subtracted the running mean from every reward. In v2 to v4 that mean was negative, so
a step in which nothing happened was paid, and surviving forever was worth as much as a clear or
more. Their scores are what those nets really did, but they do not show what recurrent PPO can do
with the reward as it was meant. None has been trained again. The `--critic-warmup` of v3 also
changed the policy, which it should have left alone; that is mended too. The critics of these nets
learned the old reward; `--critic-warmup` is there for a resume from one.

- Pure RL does learn to survive longer and eat more dots, but it is still far below the old
  warm-started baseline and the 80 of 100 success bar.
- The policy oscillates and buffers blocked directions much more than the old baseline:
  5-6 reversals per 100 steps versus about 1.1, and wall-direction requests on 10-17% of
  steps versus 0%. Many deaths enter doomed corridors even though the view already predicts
  low survival.
- Recurrence is doing real work; resetting the GRU hidden state every step lowers dots.
- The new action-state observation and the reward/discount changes did not close the gap in
  2M to 3M steps. More blind PPO tuning is not justified by these runs, nor ruled out: see the fault
  above.

### LLM and Fireworks side track

- Local Qwen3-0.6B LoRA imitation reached 0.668 action agreement with a PPO teacher and
  played with no invalid actions, but scored about 41% of the teacher and did not clear
  level 1. It is imitation, not an RL player.
- Fireworks free-tier SFT completed and promoted a smoke adapter, but it was only a pipeline
  check. Free-tier RL sampling was too slow for practical iterative training: a tiny smoke
  run took 20 minutes for 4 short episodes and produced zero optimizer steps after the
  reward-variance filter.
- The LLM path is not fast enough for live Pac-Man and is not competitive as the main learner.
  It stays documented as an archived side experiment.

## Revised plan: planner as teacher, better state tracking, and memory

The planner is not contamination. It is the strongest Pac-Man player in the repo, and using
its games as training material is like a human reading a how-to-play book or watching an
expert video. At evaluation time the learned network still acts alone: no planner rollouts,
labels, routes, or scripted actions. Planner demonstrations are training data only.

The pure-RL runs remain a useful ablation, but they should not be the only route. The old
learned baseline (`pac21_sticky_best.pt`, 32 of 100 selection clears) already showed that
planner-guided learning works. It was trained before the early-turn buffering fix and on the
old 150-value view.

### Step 1: record teacher demonstrations on the better state view

- Use the current planner with early-turn buffering under sticky actions 0.25 and start delay
  0-30 as the teacher. It clears 100 of 100 level-21 boards under these conditions.
- Record fresh planner games on training seeds only, with the 172-value
  `maze_turns_actions` view and the planner's action scores. Start with level 21, then levels
  1 to 21 for the full-game chain.
- Treat turn timing as an explicit state problem. The view now carries the buffered desired
  direction, last requested action, last played action, sticky override flag, pause frames,
  and cornering state. `maze_turns_actions_history` appends a 6-step action-history window
  (280 values) if the copy still loses timing information.
- A recurrent memory alternative already exists: `killscreen.ppo_recurrent` and
  `train_sim_rl.py` provide a GRU recurrent PPO policy, and `eval_sim_learned.py` resets its
  hidden state per episode. A feedforward history window is preferable for planner-copy and
  DAgger training because each recorded row is a self-contained observation with a direct
  action label, so cross-entropy training and prefix widening from `maze_turns_actions`
  work without sequence batching or hidden-state resets. Keep recurrent memory for
  longer-horizon RL fine-tuning if the 6-step window is not enough.
- Keep all real boards, routes, and recorded games under gitignored `data/`.

### Step 2: copy and correct the teacher

- Train a feedforward actor-critic copy on the new view, using hard planner labels and
  planner scores as soft targets. Measure whether the copy learns turn timing better than the
  old 32 of 100 baseline.
- Run DAgger/correction rounds: the policy plays about 80% of turns while the planner labels
  every live step. Train on all live rows, disagreement rows, and near-death rows, with a KL
  anchor to the previous copy and a champion gate.
- Compare every copy on the same 100 selection seeds. First target is at least 50 of 100
  clears, then 80 of 100. Use 20 diagnostics seeds for quick iteration before the full
  selection block.
- If the feedforward copy still struggles with sticky timing, try the 6-step history window
  before a recurrent policy trained on the same teacher rows. Keep the old `maze_turns` and
  `maze_turns_actions` views frozen so existing checkpoints still load.

### Step 3: RL fine-tuning and ablation

- Status: Steps 1 and 2 are working. The guided buffer copy has passed the selection and
  final-test clear targets (98/100 and 93/100, in the simulator, the second without a saved record) with
  0.52 and 0.62 lives lost.
- PPO fine-tuning from the earlier round-12 copy did not clearly reduce lives lost. A
  bounded PPO or correction attempt from the selected buffer copy is still an option if lives
  lost needs to fall below 0.50, but the main remaining gaps are the full-game chain and live
  MAME, where the selected copy clears 83 of 100 against 91 for the same games in the simulator.
- Report three separate numbers, and say which are from the simulator: pure RL from scratch (1 of
  100), planner-guided copy (98 of 100 selection, 93 of 100 final test without a saved record,
  both in the simulator), and guided copy plus RL if run.
- Keep the planner out of evaluation. No planner rollouts, labels, routes, or scripted action
  selection at evaluation time.
- Stop spending compute on from-scratch PPO and on LLM training. The LLM and Fireworks PRs
  remain archived references.

### Step 4: full-game chain and kill screen

- The level-21 learned policy is strong, but the full-game chain remains unsolved. A 64-game
  buffer-view chain teacher cleared levels 1 to 21 in all 64 games (51 with no lost life, 15
  lives lost total). Two targeted chain DAgger rounds followed. The best chain copy reached
  mean highest level 2.25 and 1.25 levels cleared on 20 diagnostics chain games; single-level
  diagnostics cleared levels 1, 2 and 3 in 15/20 each with 1.6 to 1.75 lives lost. Level-split
  and ensemble policy adapters were added, but ensembles did not beat the single temp-1.0
  checkpoint on selection seeds (0.53 and 0.55 lives lost versus 0.52, in the simulator).
- A 322-value level/dots view scored 1.6 mean highest level, and chain-only training scored
  1.75, both worse than the mixed chain copy.
- The gap is fundamental: surviving 235 boards with three lives needs near-planner zero-death
  play on each board, while the current 2-layer MLP on local scalar features is far from it.
  Training is paused here.
- If reopened, choose one of two paths and label it clearly:
  1. Search-free: a spatial board-map network (CNN/ResNet over maze, dots, entities) with
     separate levels 1-20 and 21+ nets, MAME feature parity fixed, and thousands of teacher
     and DAgger games. Possible in theory, brutal ROI.
  2. Search plus learning: a learned policy and value network guiding a small Rust search
     without hand-coded route files (AlphaZero/MuZero style). This is the realistic path to a
     learned-agent kill screen, but it is not a search-free learned policy.
- Final-test seeds 800200-800299 were used once for the selected buffer checkpoint. Do not
  reuse them for selection. Do not claim a MAME result before live confirmation.

### Post-pause gate results (December 29, 2026)

- **MAME-missing fields matter.** In the simulator, baseline selection was 98/100 clears and 0.52
  lives. The live-MAME fallback view scored 55/100 and 1.86 lives zero-shot; retraining on that view
  recovered only to 91/100 and 0.70 lives. Zeroing the fields scored 0/100. Do not drop them
  without RAM addresses or accepting the loss.
- **Failures cluster by seed.** Selected and temp-0.5 checkpoints correlated strongly per
  seed (Spearman 0.87 selection, 0.96 diagnostics). This is mostly shared hard states or
  seeds, not independent policy-specific traps.
- **Residual MLP helps from scratch, not enough.** Residual reached 16/20 selection clears
  and 0.75 lives from scratch on the original buffer data, against 5/20 and 2.70 for the MLP,
  but still trails the long-trained MLP (19/20 and 0.45 on 20 seeds).
- **Simple spatial grid did not pass.** On a matched 225k-row grid dataset, scratch hybrid
  beat scratch MLP/residual (9/20 versus 0/20 and 2/20), but fine-tuned vector MLP beat
  fine-tuned hybrid (17/20 and 0.95 lives versus 16/20 and 1.15). The cheap gate for pushing
  a spatial model is not met; do not start a search rewrite on this evidence.
- **Next if reopened:** use the retrained MAME-fallback checkpoint as the canonical
  live-MAME deployment prior (91/100 selection clears, 0.70 lives, in the simulator) instead of
  chasing the missing RAM fields now. Try a much larger spatial dataset or a better spatial architecture
  only with a clear gate; otherwise continue the small, benchmarked L21+ learned policy/value
  plus Gumbel search prototype and report the `0-sim` curve separately.
- **Search prototype (December 30, 2026):** `sim/core` now shares `Arc<Board>` across search
  nodes; `sim/search` has a rayon `BatchSim` and a Gumbel/sequential-halving search with
  explicit sticky chance branches and an `Evaluator` trait. Release benchmark on level 21:
  1.12M to 1.38M simulator steps/s across 1 to 256 batch copies; heuristic Gumbel prototype
  about 0.01 to 0.03 ms per decision at 8 to 32 simulations. The heuristic evaluator is a
  placeholder. Next is connecting the learned prior and a survival/progress value head, then
  applying the gate at 32 to 64 simulations on fresh L21 seeds.

### Search prototype stop rule (December 30, 2026)

Before running the learned-prior Gumbel search evaluation, the rule is:

- Model: `data/checkpoints/pac21_spatial_prior_large.pt`.
- Seeds: fresh diagnostics seeds 800020-800039 (20 games), level 21, sticky actions
  0.25, start delay 0-30, greedy search, 5000-step cap.
- Compare `--sims` 0, 16, 32 and 64 with the same seeds.
- **Continue the search prototype only if** a 32 or 64 simulation setting clears at least
  15 of 20 boards, loses at most 0.50 lives per board, and clearly improves over `0-sim`
  (at least 5 more clears or at least half the lives lost).
- **Otherwise stop** the search prototype and pause Pac-Man work. Passing this rule is only
  permission to continue; the real gate before levels 1-20 or full games remains at most
  0.05 deaths per board at 32-64 simulations on 300 fresh L21 seeds, with the `0-sim` result
  reported beside it.

**Stop-rule result (December 30, 2026).** On fresh diagnostics seeds 800020-800039 with the
large spatial prior/value model (`data/checkpoints/pac21_spatial_prior_large.pt`, 89.6%
held-out action accuracy):

| simulations | clears | zero-death clears | mean lives lost | mean steps |
|---:|---:|---:|---:|---:|
| 0 | 1/20 | 0 | 2.95 | 1034 |
| 16 | 0/20 | 0 | 3.00 | 720 |
| 32 | 0/20 | 0 | 3.00 | 947 |
| 64 | 0/20 | 0 | 3.00 | 1230 |

The search was wrong when these four rows were measured: below the root, the exploration term
multiplied a move's value instead of its prior, and the search played on after a game over. On
December 31, 2026 the corrected search played the same seeds until the rule could no longer be met:
it cleared 0 of the first 9 games at 32 simulations and 0 of the first 6 at 64, with 3 lives lost
in each (no saved record of this partial rerun). So at most 14 of 20 were left, and the search stays
stopped. The table's own results are in `reports/pac21_search_stop_rule.json`.

Both the table and the rerun used a root schedule that is not the published one. Sequential halving
shares the simulations evenly over its rounds. Here every round shares out all that are left, so the
first round, over all five moves, spends 30 of 32 or 60 of 64, and the later rounds that compare the
best moves get 2 or 4. The results are for this search, not for the published one.

The rule required at least 15/20 clears and at most 0.50 lives lost at 32 or 64 simulations,
with a clear gain over 0-sim. It failed. The learned search prototype is stopped and Pac-Man
work is paused. The new Rust leaf features, simulator observation mode, spatial prior/value
model, training script and search evaluator remain in the codebase as negative-result tools.

### Stop rules

- One bounded experiment per hypothesis, with a 2M-step or 2-round cap before checking the
  diagnostics seeds.
- Promote only when a change clearly improves the 100-seed selection clear rate.
- Record negative results and keep the best checkpoint as champion.
