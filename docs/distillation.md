# Text observation and LLM distillation (Flywheel)

Status: side experiment. The LLM path is documented here for completeness; see
`docs/pacman-learned-plan.md` for the current Pac-Man RL results and plan. It is not
the main route to a strong Pac-Man agent.

`KillscreenEnv(obs_mode="text")` returns a ~1.2 KB prompt rendered from RAM and
video RAM: a 28x31 maze grid (walls, dots, energizers, Pac-Man, ghosts with
frightened/eyes glyphs) plus a status line with tile positions, ghost states,
dots remaining, level, lives and score. The layout and glyphs live in the
`[text]` section of `games/pacman.toml`; `killscreen/text.py` renders it.

- `scripts/export_teacher.py` plays the PPO champion and writes
  `(text state -> action)` JSONL rows in Flywheel's `messages` format, plus a
  held-out eval file.
- `flywheel/pacman.yaml` is a Flywheel config (started from `flywheel init`)
  for Qwen/Qwen3-0.6B LoRA with `eval.metric: command` and
  `scripts/flywheel_scorer.py`, which scores action agreement with the teacher.
- `scripts/gameplay_eval.py` plays real Pac-Man through `KillscreenEnv` in
  lockstep with either a local Hugging Face model plus PEFT adapter
  (`--backend local`) or an OpenAI-compatible chat completions endpoint such as
  Fireworks (`--backend fireworks`), reporting score, highest level and invalid
  actions against random and the PPO teacher. The reusable policy layer is
  `killscreen.llm_policy`.

  Local adapter:

  ```
  KILLSCREEN_ROM_PATH=/path/to/roms uv run python scripts/gameplay_eval.py \
      --backend local --base-model Qwen/Qwen3-0.6B \
      --adapter data/flywheel/artifacts/pacman/runs/<run>/adapter \
      --seeds 10000-10004 --max-steps 2000
  ```

  Fireworks endpoint (key from `FIREWORKS_API_KEY`, never printed):

  ```
  KILLSCREEN_ROM_PATH=/path/to/roms FIREWORKS_API_KEY=... \
      uv run python scripts/gameplay_eval.py \
      --backend fireworks --model accounts/fireworks/models/<model> \
      --seeds 10000-10004 --max-steps 2000
  ```

See `docs/flywheel-integration.md` for the design and
`docs/flywheel-proposal.md` for changes that would help Flywheel support
sequential gameplay evals.

## Distillation results (Pac-Man, seeds 10000-10002, greedy, max 2000 steps)

| policy | score | dots eaten | ghosts eaten | highest level |
|---|---:|---:|---:|---:|
| random | 586.7 | 57.3 | 0.0 | 1.0 |
| LLM: Qwen3-0.6B + LoRA adapter | 1,640 | 132 | 1.0 | 1.0 |
| PPO teacher (first agent, one game) | 3,980 | 182 | 5.0 | 1.0 |

- Flywheel run `pacman-8b27ad5656`: 10,907 training rows, LoRA r16, 682 steps,
  47 min on the Strix Halo ROCm setup, final train loss 0.22, valid loss 0.20,
  peak 1.5 GiB.
- Flywheel compare on 250 held-out states (`eval.metric: command` with
  `scripts/flywheel_scorer.py`, action agreement with the teacher):
  candidate **0.668** vs base **0.260**, delta +0.408, 95% interval
  [+0.328, +0.484], 122 better / 108 tied / 20 worse, clears the 0.01 margin.
  Report: `reports/flywheel_pacman_compare.md`. The candidate is not promoted;
  Flywheel requires human approval (`flywheel promote pacman-8b27ad5656
  -c flywheel/pacman.yaml --approve`).
- Gameplay: the adapter played real Pac-Man in lockstep with 0 invalid replies
  out of 3,045 steps, scored 2.8x random, and reached 41% of the teacher's
  score. It did not clear level 1. The base model replied `right` to every
  state; the adapter produced a varied action distribution. Greedy play is
  deterministic, so the three seeds are the same episode.
