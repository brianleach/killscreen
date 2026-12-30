# Glossary

Plain-language definitions for terms used in the Killscreen docs and reports.

## Action

One input choice for the game, such as `noop`, `up`, `down`, `left`, or `right`.
An action is held for a short number of frames.

## Action-state observation

Extra values appended to a maze view to show hidden timing information: the
buffered desired direction, the last requested action, the last played action,
whether sticky actions overrode the request, pause frames, and cornering state.
See `maze_turns_actions`, `maze_turns_actions_history` and
`maze_turns_actions_history_buffer`.

## Actor and critic

In PPO, the actor chooses actions and the critic estimates how much return is
expected from a state. The actor is the policy that plays the game at
evaluation time.

## Behavior cloning

Training a policy to copy a teacher's actions, like learning from worked
examples in a guide. It is simple and strong when the student stays close to
the teacher's states, but it does not automatically learn how to recover after
a mistake.

## Champion and gate report

A champion is the current best checkpoint kept for a run. A gate report
compares a candidate checkpoint with the champion on held-out seeds and records
whether the candidate should replace it.

## Checkpoint

A saved copy of a model's weights and metadata, such as the observation mode
and action count. Checkpoints are written under gitignored `runs/` or `data/`,
not committed.

## Clean-room simulator

A rules engine written from measured behavior and public knowledge, without
copying ROM code, disassembly, artwork, or route data. Killscreen's Pac-Man and
Donkey Kong simulators run faster than MAME and are validated against MAME
traces. Real boards, routes, and runtime tables stay under gitignored `data/`.

## Curriculum

Training in stages from easier to harder conditions. Examples: starting with
less sticky-action noise and raising it to 0.25, or starting with shorter
episodes before full games.

## DAgger

DAgger means Dataset Aggregation. The student policy plays the game, the
teacher labels every state the student actually reaches, and the student is
retrained on the combined data. Unlike plain behavior cloning, DAgger shows the
student how to recover from its own mistakes. In Killscreen, the planner is the
teacher and the learned network is the student.

## Diagnostics seeds

Reserved evaluation seeds used for quick iteration and failure inspection.
They are not the final test. The current diagnostics block is
`800000-800099`.

## Episode

One play segment, usually from a reset until game over, level clear, a lost
life, or a step limit.

## Early-turn buffering

Pac-Man can remember a desired direction and take the turn as soon as the tile
allows it. Requesting the turn a little early makes sticky-action repeats
harmless. The current planner uses early-turn buffering.

## Final test seeds

Reserved seeds that are run once, only after a candidate is chosen. They must
not be used for training or checkpoint selection. The current final test block
is `800200-800299`.

## Frame skip

The number of emulator or simulator frames advanced for one decision. Killscreen
commonly uses 4 frames per step.

## Gate report

A markdown report under `reports/` that compares a candidate checkpoint with
the current champion using fixed seeds and metrics.

## Imitation learning

Learning from a teacher's demonstrations instead of only from game rewards.
Behavior cloning and DAgger are imitation-learning methods.

## Kill screen

The point where an original arcade game breaks or becomes unplayable, such as
Pac-Man level 256 or Donkey Kong level 22.

## Live MAME

Running the real arcade game in stock MAME through Killscreen's Lua bridge.
Simulator results are confirmed in live MAME before being reported as final
claims.

## LLM distillation

Training a language model to imitate a teacher policy from text observations.
Killscreen's Qwen3-0.6B LoRA experiment is a side experiment, not the main
Pac-Man learner. LLM inference is much slower per game decision than a small
numeric policy.

## LoRA

Low-Rank Adaptation. A small set of trainable adapter weights attached to a
larger frozen model. It is used for the local LLM distillation experiment and
the Fireworks training experiments.

## MAME

Multiple Arcade Machine Emulator. Killscreen uses stock MAME through its Lua
scripting API. No ROMs or BIOS files are included.

## Maze view

A numeric observation built from the game's memory. `maze` describes corridor
distances and dots. `maze_turns` adds the chance of surviving a run in each
direction and ghost timing features. Newer variants append action state and
history without changing the old views.

## Near-death starts

Practice episodes that begin a short time before a life was lost, so the policy
gets more training on dangerous states and recovery.

## Observation

What the policy sees at each step. It can be screen pixels, RAM features, a
numeric maze view, or text.

## Planner or teacher

A search-based player that tries moves in the simulator and chooses strong
actions. The planner can generate demonstrations and labels for a learned
student, like a strategy guide or expert video. It is not used at evaluation
time for a learned policy.

## Policy

The learned function that chooses an action from an observation.

## PPO

Proximal Policy Optimization. A reinforcement-learning algorithm that updates a
policy from game rewards while limiting how far each update moves it.

## Prefix widening

Starting training from a checkpoint trained on a shorter view by adding zero
weights for the new values at the end of a wider view. The old policy behaves
the same until the new inputs are trained.

## Recurrent policy

A policy with memory, such as a GRU, that carries hidden state across steps.
This helps with timing and sticky actions. The current pure-RL Pac-Man policy
is recurrent.

## Reward and shaped reward

A numeric signal for learning. The game reward pays for score, dots, ghosts,
clears, and lost lives. A shaped reward adds or reweights terms such as a step
cost or a separate death penalty.

## Rollout

A sequence of actions played in an environment, usually used to collect
training data or evaluate a policy.

## Selection seeds

Reserved seeds used to choose between checkpoints. They are separate from
diagnostics and final test seeds. The current selection block is
`800100-800199`.

## SFT

Supervised fine-tuning. Training a model to predict target answers from labeled
examples. The Fireworks smoke test used SFT on teacher action rows.

## Sticky actions

With probability 0.25, the game repeats the last played action instead of the
new requested action. This models imperfect arcade controls and makes turn
timing harder.

## Teacher and student

The teacher is the strong planner or guide. The student is the learned policy
being trained to imitate or improve on it. At evaluation time only the student
acts.

## Trajectory

The sequence of states, actions, and rewards from one episode.

## View

Another name for observation, especially the numeric feature vectors such as
`maze_turns` and `maze_turns_actions_history`.
