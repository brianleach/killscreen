# Flywheel integration (milestone 6)

Distillation: the PPO champion is the teacher, a small LLM is the student.
Flywheel (github.com/brianleach/flywheel) trains the LoRA adapter, gates it
against the base, and leaves promotion to a human. The Killscreen repo does
not modify Flywheel.

## What was verified in Flywheel's code

- Rows are JSONL of `{"messages": [...], "meta": {...}}` (src/flywheel/tasks/lora_llm.py).
  A row whose last message is `assistant` is labeled; the labeler leaves it alone.
- `sources: [{type: file, path: ...}]` imports a JSONL file into the versioned
  dataset; rows whose prompt key matches an eval row are dropped from training
  (src/flywheel/stages/collect.py).
- `eval.metric: command` runs `eval.command` (argv, no shell, cwd = config root)
  once per eval row with `{"key", "row", "answer"}` JSON on stdin and reads a
  0..1 score from the last non-empty stdout line (src/flywheel/stages/gate.py).
  Eval rows need no reference answer for this metric.
- Training runs in a subprocess with `train.python` / `FLYWHEEL_PYTHON`; the
  torch backend is transformers + PEFT LoRA in bf16 (docs/backends.md).
- `root` in the config can be any path, so all Flywheel state lives under
  `killscreen/data/flywheel/` (gitignored).

## Integration design

1. **Text observation** (`obs_mode="text"` in `KillscreenEnv`). One text prompt
   per step: instructions and action list, the 28x31 maze grid read from video
   RAM at 0x4040 (walls `#`, dots `.`, energizers `o`, Pac-Man `@`, ghosts
   `B/P/I/C`, frightened lowercase, eyes `x`), and a one-line status with
   Pac-Man and ghost tile positions, ghost states, dots remaining, level, lives,
   score. About 1.2 KB (~300 tokens) per state. The layout and glyphs are data
   in `[text]` in `games/pacman.toml`; the renderer is `killscreen/text.py`.
2. **Exporter** (`scripts/export_teacher.py`). The PPO champion plays episodes
   (sticky actions 0.25 and start delay 0-30 for state diversity) and writes
   `(text state -> teacher action)` rows. Training rows end in an `assistant`
   turn with the action name. Eval rows (different seeds) hold only the prompt
   plus `meta.teacher_action`.
3. **Scorer** (`scripts/flywheel_scorer.py`). Follows Flywheel's command
   contract: parses an action from the model reply and prints 1.0 when it
   matches `row.meta.teacher_action`, else 0.0. This is the Flywheel gate
   metric; it is action agreement, not gameplay.
4. **Flywheel config** (`flywheel/pacman.yaml`), started from `flywheel init`:
   Qwen/Qwen3-0.6B (thinking disabled), LoRA r16, max_seq_len 512, one epoch,
   `eval.metric: command` with the Killscreen scorer, gate margin 0.01.
   Run from a Flywheel checkout with `FLYWHEEL_PYTHON` pointing at the LoRA venv.
5. **Gameplay eval** (`scripts/gameplay_eval.py`). Loads the base model plus the
   adapter and plays real Pac-Man through `KillscreenEnv` in lockstep: each
   step the rendered text state is the prompt, the reply is parsed to an action
   and stepped. Reports score, highest level, dots eaten, ghosts eaten against
   the random baseline and the PPO teacher on the same seeds. Action-match
   accuracy alone is not enough; this is the number that says how it plays.

## Why the gate metric is agreement, not gameplay

Flywheel's command scorer is stateless per row: it sees one prompt, one reply,
and the row, after the model server has stopped. A gameplay episode needs
hundreds of sequential lockstep decisions against the emulator, so it cannot
be expressed as a per-row command. The gate therefore measures teacher
agreement, and `scripts/gameplay_eval.py` measures actual play.

## Results

- Training: run `pacman-8b27ad5656`, 10,907 rows (rows longer than
  `max_seq_len: 512` skipped: 0), 682 steps, 47 min on ROCm, final train loss
  0.22, valid loss 0.20, peak 1.5 GiB.
- Flywheel compare (250 held-out states, command scorer = teacher action
  agreement): candidate 0.668 vs base 0.260, delta +0.408, 95% interval
  [+0.328, +0.484], 122 better, 108 tied, 20 worse. Clears the 0.01 margin.
  Not promoted: Flywheel's rule is human approval.
- Gameplay (seeds 10000-10002, greedy, max 2000 steps): random 587 score /
  57 dots; LLM 1,640 / 132 dots / 1 ghost / 1,015 steps / 0 invalid replies of
  3,045; PPO teacher 3,980 / 182 dots / 5 ghosts / 1,125 steps. Highest level
  1 for all; no level clears.
- Lessons: Flywheel runs `eval.command` from the config's `root`, and its row
  normalizer moves extra top-level keys into `row.meta`; both are documented
  in the repo's README and were fixed in `flywheel/pacman.yaml` and
  `scripts/flywheel_scorer.py`.
